import json
import logging

import pandas as pd

from concurrent_fetcher import ConcurrentFetcher

logger = logging.getLogger(__name__)


def optional_float(value):
    return None if pd.isna(value) else float(value)


def optional_int(value):
    return None if pd.isna(value) else int(value)


def local_datetime_string(value):
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return None
    if getattr(timestamp, "tzinfo", None) is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp.isoformat(timespec="seconds")


class PriceService:
    def __init__(
        self,
        yfinance_client,
        sender,
        max_workers,
        rate_limit_wait_seconds=120,
        state_store=None,
    ):
        self.yfinance_client = yfinance_client
        self.sender = sender
        self.state_store = state_store
        self.fetcher = ConcurrentFetcher(
            self.yfinance_client.get_price_history,
            max_workers,
        )
        self.rate_limit_wait_seconds = float(rate_limit_wait_seconds)

    def _build_payload(self, ticker, history, cutoff_date=None):
        prices = []
        latest_seen = cutoff_date[:10] if cutoff_date else None
        for _, row in history.copy().reset_index().iterrows():
            dt_str = local_datetime_string(row.get("Date"))
            if not dt_str:
                continue
            date_only = dt_str[:10]
            # Filter out rows already stored on or before cutoff_date
            if cutoff_date and date_only <= cutoff_date[:10]:
                continue
            if latest_seen is None or date_only > latest_seen:
                latest_seen = date_only
            prices.append({
                "ticker": ticker,
                "datetime": dt_str,
                "open": optional_float(row.get("Open")),
                "high": optional_float(row.get("High")),
                "low": optional_float(row.get("Low")),
                "close": optional_float(row.get("Close")),
                "volume": optional_int(row.get("Volume")),
                "adjustedClose": optional_float(row.get("Adj Close", row.get("Close"))),
                "timestamp": dt_str,
            })
        return prices, latest_seen

    @staticmethod
    def _parse_tickers_and_dates(payload):
        """Parse MQTT `fetch_prices` payload supporting either:
        - JSON dict with request_id: `{"request_id": "req-1", "tickers": {"CDR.WA": "2026-11-25"}}`
        - JSON dict: `{"CDR.WA": "2026-11-25", "PKO.WA": null}` (with latest known dates from DB)
        - JSON list: `["CDR.WA", "PKO.WA"]` (legacy format)
        Returns `(request_id, ticker_to_db_date)`.
        """
        raw = json.loads(payload.decode("utf-8") if isinstance(payload, bytes) else str(payload))
        request_id = None
        if isinstance(raw, dict):
            if "tickers" in raw and isinstance(raw["tickers"], (dict, list)):
                request_id = str(raw.get("request_id") or "").strip() or None
                inner = raw["tickers"]
                if isinstance(inner, dict):
                    return request_id, {
                        str(k).strip(): (str(v).strip()[:10] if v else None)
                        for k, v in inner.items()
                        if str(k).strip()
                    }
                return request_id, {str(t).strip(): None for t in inner if str(t).strip()}

            if "__request_id__" in raw:
                request_id = str(raw.get("__request_id__") or "").strip() or None

            return request_id, {
                str(k).strip(): (str(v).strip()[:10] if v else None)
                for k, v in raw.items()
                if str(k).strip() and str(k).strip() != "__request_id__"
            }
        if isinstance(raw, list):
            return None, {str(t).strip(): None for t in raw if str(t).strip()}
        return None, {}

    async def pull(self, payload):
        request_id, ticker_to_db_date = self._parse_tickers_and_dates(payload)
        tickers = sorted(ticker_to_db_date.keys())
        total = len(tickers)

        # Resolve latest known price date per ticker from both PostgreSQL payload and local state store
        request_items = []
        resolved_cutoffs = {}
        for t in tickers:
            db_date = ticker_to_db_date.get(t)
            if self.state_store is not None:
                latest_dt = self.state_store.get_latest_price_date(t, db_latest_date=db_date)
                if db_date:
                    self.state_store.set_has_prices(t, True, latest_price_date=db_date, save_now=False)
            else:
                latest_dt = db_date
            resolved_cutoffs[t] = latest_dt
            request_items.append((t, latest_dt))

        if self.state_store is not None:
            self.state_store.save()

        incremental_cnt = sum(1 for _, dt in request_items if dt is not None)
        logger.info(
            "Starting price pull for %d tickers (request_id=%s, incremental=%d, full_history=%d)",
            total,
            request_id or "none",
            incremental_cnt,
            total - incremental_cnt,
        )
        sent = skipped = failed = 0
        total_records_sent = 0

        try:
            async for item_key, history in self.fetcher.fetch_all(request_items):
                ticker = item_key[0] if isinstance(item_key, (tuple, list)) else str(item_key)
                cutoff_dt = resolved_cutoffs.get(ticker)

                if isinstance(history, Exception):
                    failed += 1
                    logger.error("Error fetching price history for %s", ticker, exc_info=history)
                    continue
                if history is None or history.empty:
                    skipped += 1
                    if cutoff_dt and self.state_store is not None:
                        self.state_store.set_has_prices(
                            ticker,
                            True,
                            latest_price_date=cutoff_dt,
                            save_now=False,
                        )
                    continue

                prices, newest_date = self._build_payload(ticker, history, cutoff_date=cutoff_dt)
                if self.state_store is not None and newest_date:
                    self.state_store.set_has_prices(
                        ticker,
                        True,
                        latest_price_date=newest_date,
                        save_now=False,
                    )

                if not prices:
                    skipped += 1
                    logger.info("No new price rows after %s for %s", cutoff_dt, ticker)
                    continue

                await self.sender.send_message("price", json.dumps(prices, ensure_ascii=False))
                logger.info(
                    "Sent %d new price records for %s (previous_latest=%s -> new_latest=%s)",
                    len(prices),
                    ticker,
                    cutoff_dt or "none",
                    newest_date,
                )
                sent += 1
                total_records_sent += len(prices)
        except Exception:
            failed += 1
            logger.exception("Error processing price task")
        finally:
            if self.state_store is not None:
                self.state_store.save()

        logger.info(
            "Price pull finished: request_id=%s sent=%d skipped=%d failed=%d total=%d records=%d",
            request_id or "none",
            sent,
            skipped,
            failed,
            total,
            total_records_sent,
        )
        completion_event = {
            "request_id": request_id,
            "status": "completed",
            "sent": sent,
            "skipped": skipped,
            "failed": failed,
            "total": total,
            "records_sent": total_records_sent,
        }
        try:
            await self.sender.send_message("price/pull-complete", json.dumps(completion_event, ensure_ascii=False))
        except Exception:
            logger.exception("Failed to send price/pull-complete MQTT notification")
