import csv
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

FIELDNAMES = [
    "ticker",
    "has_data",
    "has_prices",
    "latest_price_date",
    "last_fetched_at",
]


class TickerStateStore:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data = {}  # ticker -> {has_data, has_prices, latest_price_date, last_fetched_at}
        self._load()

    def _load(self):
        if not self.path.exists():
            logger.info("Ticker state file does not exist yet: %s", self.path)
            return
        try:
            with self.path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    t = (row.get("ticker") or "").strip().upper()
                    if not t:
                        continue
                    has_data = (row.get("has_data") or "").strip().lower() in ("1", "true", "yes")
                    has_prices = (row.get("has_prices") or "").strip().lower() in ("1", "true", "yes")
                    latest_price_date = (row.get("latest_price_date") or "").strip() or None
                    last_fetched_at = (row.get("last_fetched_at") or "").strip() or None
                    if latest_price_date:
                        has_prices = True
                    self._data[t] = {
                        "has_data": has_data,
                        "has_prices": has_prices,
                        "latest_price_date": latest_price_date,
                        "last_fetched_at": last_fetched_at,
                    }
            logger.info("Loaded %d ticker states from %s", len(self._data), self.path)
        except OSError:
            logger.exception("Failed to read ticker state file: %s", self.path)

    def _save_unlocked(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
                writer.writeheader()
                for ticker, vals in sorted(self._data.items()):
                    writer.writerow({
                        "ticker": ticker,
                        "has_data": "1" if vals.get("has_data") else "0",
                        "has_prices": "1" if vals.get("has_prices") else "0",
                        "latest_price_date": vals.get("latest_price_date") or "",
                        "last_fetched_at": vals.get("last_fetched_at") or "",
                    })
        except OSError:
            logger.exception("Failed to save ticker state file: %s", self.path)

    def save(self):
        with self._lock:
            self._save_unlocked()

    def get(self, ticker):
        t = str(ticker).strip().upper()
        with self._lock:
            entry = self._data.get(t)
            if not entry:
                return {
                    "has_data": False,
                    "has_prices": False,
                    "latest_price_date": None,
                    "last_fetched_at": None,
                }
            return dict(entry)

    def get_latest_price_date(self, ticker, db_latest_date=None):
        """Return the most recent known price date (YYYY-MM-DD) between local state store and DB."""
        stored = self.get(ticker).get("latest_price_date")
        db_dt = str(db_latest_date).strip()[:10] if db_latest_date else None
        if stored and db_dt:
            return max(stored[:10], db_dt)
        return (stored[:10] if stored else None) or db_dt

    def set_has_data(self, ticker, value=True, save_now=True):
        t = str(ticker).strip().upper()
        if not t:
            return
        with self._lock:
            entry = self._data.setdefault(
                t,
                {
                    "has_data": False,
                    "has_prices": False,
                    "latest_price_date": None,
                    "last_fetched_at": None,
                },
            )
            entry["has_data"] = bool(value)
            if save_now:
                self._save_unlocked()

    def set_has_prices(self, ticker, value=True, latest_price_date=None, save_now=True):
        t = str(ticker).strip().upper()
        if not t:
            return
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock:
            entry = self._data.setdefault(
                t,
                {
                    "has_data": False,
                    "has_prices": False,
                    "latest_price_date": None,
                    "last_fetched_at": None,
                },
            )
            entry["has_prices"] = bool(value)
            entry["last_fetched_at"] = now_iso
            if latest_price_date:
                clean_dt = str(latest_price_date).strip()[:10]
                prev_dt = entry.get("latest_price_date")
                if not prev_dt or clean_dt >= prev_dt[:10]:
                    entry["latest_price_date"] = clean_dt
            if save_now:
                self._save_unlocked()

    def should_pull_stock(self, ticker):
        return not self.get(ticker)["has_data"]

    def should_pull_prices(self, ticker):
        return not self.get(ticker)["has_prices"]
