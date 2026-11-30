import json
from pathlib import Path
import sys
import tempfile
from typing import Any, List, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from price_service import PriceService
from ticker_state_store import TickerStateStore


def _run_coro_sync(coro):
    """Drive a pure in-memory coroutine without creating OS sockets/ProactorEventLoop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class _MockYfinanceClient:
    def get_price_history(self, item: Any) -> pd.DataFrame:
        ticker = item[0] if isinstance(item, (tuple, list)) else str(item)
        if ticker == "FAIL":
            raise RuntimeError("Simulated network failure")
        if ticker == "EMPTY":
            return pd.DataFrame()
        dates = pd.to_datetime(["2026-11-25", "2026-11-26", "2026-11-27"])
        df = pd.DataFrame(
            {
                "Date": dates,
                "Open": [100.0, 101.0, 102.0],
                "High": [102.0, 103.0, 104.0],
                "Low": [99.0, 100.0, 101.0],
                "Close": [101.0, 102.0, 103.5],
                "Volume": [10000, 12000, 15000],
            }
        ).set_index("Date")
        return df


class _MockSender:
    def __init__(self) -> None:
        self.published: List[Tuple[str, Any]] = []

    async def send_message(self, topic: str, payload_str: str) -> None:
        self.published.append((topic, json.loads(payload_str)))


class _DeterministicFetcher:
    """In-loop async fetcher so unit tests do not spawn background thread pools."""

    def __init__(self, fn) -> None:
        self.fn = fn

    async def fetch_all(self, items):
        for item in items:
            try:
                yield item, self.fn(item)
            except Exception as exc:
                yield item, exc


def test_parse_tickers_and_dates_variants() -> None:
    # 1. Correlation envelope with request_id and dict
    rid, mapping = PriceService._parse_tickers_and_dates(
        json.dumps({"request_id": "routine-001", "tickers": {"AAPL": "2026-11-25T00:00:00", "SNOW": None}})
    )
    assert rid == "routine-001"
    assert mapping == {"AAPL": "2026-11-25", "SNOW": None}

    # 2. Correlation envelope with list of tickers
    rid_list, mapping_list = PriceService._parse_tickers_and_dates(
        json.dumps({"request_id": "routine-002", "tickers": ["AAPL", "MAIR"]})
    )
    assert rid_list == "routine-002"
    assert mapping_list == {"AAPL": None, "MAIR": None}

    # 3. Legacy flat dict
    rid_flat, mapping_flat = PriceService._parse_tickers_and_dates(
        json.dumps({"AAPL": "2026-11-20", "PKO.WA": ""})
    )
    assert rid_flat is None
    assert mapping_flat == {"AAPL": "2026-11-20", "PKO.WA": None}

    # 4. Legacy flat list
    rid_arr, mapping_arr = PriceService._parse_tickers_and_dates(json.dumps(["CDR.WA", "11B.WA"]))
    assert rid_arr is None
    assert mapping_arr == {"CDR.WA": None, "11B.WA": None}


def test_build_payload_incremental_cutoff_filtering() -> None:
    sender = _MockSender()
    svc = PriceService(_MockYfinanceClient(), sender, max_workers=2)
    hist = _MockYfinanceClient().get_price_history("AAPL")

    # Cutoff at 2026-11-25 should skip 2026-11-25 and only emit 2026-11-26 and 2026-11-27
    prices, newest = svc._build_payload("AAPL", hist, cutoff_date="2026-11-25")
    assert len(prices) == 2
    assert newest == "2026-11-27"
    assert [p["datetime"][:10] for p in prices] == ["2026-11-26", "2026-11-27"]
    assert prices[-1]["close"] == 103.5

    # Cutoff at 2026-11-27 (already up-to-date) should return 0 rows
    prices_up_to_date, newest_up_to_date = svc._build_payload("AAPL", hist, cutoff_date="2026-11-27")
    assert len(prices_up_to_date) == 0
    assert newest_up_to_date == "2026-11-27"


def test_pull_publishes_incremental_prices_and_pull_complete_event() -> None:
    sender = _MockSender()
    client = _MockYfinanceClient()
    with tempfile.TemporaryDirectory() as tmpdir:
        state_store = TickerStateStore(Path(tmpdir) / "ticker_state.csv")
        svc = PriceService(client, sender, max_workers=2, state_store=state_store)
        svc.fetcher = _DeterministicFetcher(client.get_price_history)

        payload = json.dumps(
            {
                "request_id": "pull-test-99",
                "tickers": {
                    "AAPL": "2026-11-25",   # 2 new rows (Nov 26, Nov 27)
                    "SNOW": "2026-11-27",   # 0 new rows -> skipped
                    "EMPTY": None,          # empty df -> skipped
                    "FAIL": None,           # exception -> failed
                },
            }
        )
        _run_coro_sync(svc.pull(payload))

        price_msgs = [m for t, m in sender.published if t == "price"]
        complete_msgs = [m for t, m in sender.published if t == "price/pull-complete"]

        assert len(price_msgs) == 1
        assert len(price_msgs[0]) == 2
        assert price_msgs[0][0]["ticker"] == "AAPL"

        assert len(complete_msgs) == 1
        comp = complete_msgs[0]
        assert comp["request_id"] == "pull-test-99"
        assert comp["status"] == "completed"
        assert comp["sent"] == 1
        assert comp["skipped"] == 2
        assert comp["failed"] == 1
        assert comp["total"] == 4
        assert comp["records_sent"] == 2

        # State store should be updated to 2026-11-27 for AAPL
        assert state_store.get_latest_price_date("AAPL") == "2026-11-27"


def test_ticker_state_store_persistence_and_date_reconciliation() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "state.csv"
        store = TickerStateStore(csv_path)
        store.set_has_prices("AAPL", True, latest_price_date="2026-11-20")
        assert store.get_latest_price_date("AAPL", db_latest_date="2026-11-25") == "2026-11-25"
        assert store.get_latest_price_date("AAPL", db_latest_date="2026-11-18") == "2026-11-20"

        # Reload from disk and verify persistence
        reloaded = TickerStateStore(csv_path)
        assert reloaded.get("AAPL")["has_prices"] is True
        assert reloaded.get_latest_price_date("AAPL") == "2026-11-20"
