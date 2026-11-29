import contextlib
import io
import logging
import os
from datetime import date, datetime, timedelta

import yfinance as yf
from yfinance.exceptions import YFRateLimitError

logger = logging.getLogger(__name__)


def configure_yfinance_cache(cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    yf.set_tz_cache_location(cache_dir)


def resolve_adequate_period_or_start(latest_price_date):
    """Determine the smallest adequate yfinance period/start parameter given `latest_price_date` (YYYY-MM-DD).
    Returns a dict of kwargs for `yf.Ticker(ticker).history(**kwargs)` and a human-readable description.
    """
    if not latest_price_date:
        return {"period": "max"}, "period=max (initial full pull)"

    try:
        last_dt = datetime.strptime(str(latest_price_date).strip()[:10], "%Y-%m-%d").date()
    except ValueError:
        return {"period": "max"}, "period=max (unparseable date fallback)"

    today = date.today()
    gap_days = (today - last_dt).days

    if gap_days <= 0:
        return None, f"already up-to-date (latest={last_dt.isoformat()})"
    if gap_days <= 4:
        return {"period": "5d"}, f"period=5d (gap={gap_days}d since {last_dt.isoformat()})"
    if gap_days <= 25:
        return {"period": "1mo"}, f"period=1mo (gap={gap_days}d since {last_dt.isoformat()})"
    if gap_days <= 80:
        return {"period": "3mo"}, f"period=3mo (gap={gap_days}d since {last_dt.isoformat()})"
    if gap_days <= 165:
        return {"period": "6mo"}, f"period=6mo (gap={gap_days}d since {last_dt.isoformat()})"
    if gap_days <= 350:
        return {"period": "1y"}, f"period=1y (gap={gap_days}d since {last_dt.isoformat()})"

    # For gaps > 1 year, pass exact start date (1 day after latest stored price)
    start_str = (last_dt + timedelta(days=1)).isoformat()
    return {"start": start_str}, f"start={start_str} (gap={gap_days}d since {last_dt.isoformat()})"


class YfinanceClient:
    def get_info(self, ticker):
        logger.debug("Fetching stock info for %s", ticker)
        try:
            stock = yf.Ticker(ticker)
            with contextlib.redirect_stderr(io.StringIO()):
                info = stock.info

            if not isinstance(info, dict) or not (
                info.get("longName") or info.get("shortName")
            ):
                return None

            logger.debug(
                "Fetched stock info for %s with %d fields",
                ticker,
                len(info) if isinstance(info, dict) else 0,
            )
            return info

        except YFRateLimitError:
            logger.warning("Rate limit exceeded while fetching stock info for %s", ticker)
            raise
        except Exception:
            logger.exception("Failed to fetch stock info for %s", ticker)
            return None

    def get_price_history(self, request_item):
        """Fetch price history for either a plain `ticker` string or a `(ticker, latest_price_date)` tuple.
        Automatically selects an adequate incremental period/start date when `latest_price_date` is known.
        """
        if isinstance(request_item, (tuple, list)) and len(request_item) >= 2:
            ticker, latest_price_date = request_item[0], request_item[1]
        else:
            ticker, latest_price_date = str(request_item), None

        history_kwargs, mode_desc = resolve_adequate_period_or_start(latest_price_date)
        if history_kwargs is None:
            logger.info("Skipping %s: %s", ticker, mode_desc)
            return None

        logger.info("Fetching price history for %s using %s", ticker, mode_desc)
        try:
            history = yf.Ticker(ticker).history(**history_kwargs)
            logger.debug(
                "Fetched price history for %s (%s): %d rows",
                ticker,
                mode_desc,
                len(history) if history is not None else 0,
            )
            return history
        except YFRateLimitError:
            logger.warning("Rate limit exceeded while fetching price history for %s", ticker)
            raise
        except Exception:
            logger.exception("Failed to fetch price history for %s", ticker)
            return None
