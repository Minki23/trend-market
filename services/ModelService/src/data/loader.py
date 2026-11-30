from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.config.settings import Settings, load_settings, logger
from src.data.database import DatabaseManager
from src.data.xtb_universe import (
    enrich_company_name_from_xtb,
    get_xtb_tradable_tickers_list,
    load_xtb_tradable_universe,
)


def compute_indicators_from_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators (SMA-20, EMA-12, EMA-26, MACD, MACD Signal, MACD Hist,
    RSI-14, Bollinger Bands, ATR-14, OBV) directly from OHLCV price rows per stock_id when
    the `technical_indicators` table has not yet been populated for a stock.
    """
    if df.empty:
        return df.copy()

    work = df.sort_values(["stock_id", "datetime"], ascending=[True, True]).reset_index(drop=True)
    frames: List[pd.DataFrame] = []

    for sid, grp in work.groupby("stock_id", sort=False):
        g = grp.copy()
        close = g["close"].astype(np.float64)
        high = g["high"].astype(np.float64) if "high" in g.columns else close
        low = g["low"].astype(np.float64) if "low" in g.columns else close
        vol = g["volume"].fillna(0).astype(np.float64) if "volume" in g.columns else pd.Series(0.0, index=g.index)

        sma_20 = close.rolling(20, min_periods=1).mean()
        std_20 = close.rolling(20, min_periods=1).std(ddof=0).fillna(0.0)
        boll_up = sma_20 + 2.0 * std_20
        boll_low = sma_20 - 2.0 * std_20
        boll_width = np.where(sma_20 > 0, (boll_up - boll_low) / sma_20, 0.0)

        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9, adjust=False).mean()
        macd_hist = macd - macd_signal

        delta = close.diff().fillna(0.0)
        gain = delta.clip(lower=0.0).rolling(14, min_periods=1).mean()
        loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=1).mean()
        rs = gain / np.maximum(loss, 1e-12)
        rsi = np.where(loss <= 1e-12, 50.0, 100.0 - (100.0 / (1.0 + rs)))

        prev_close = close.shift(1).fillna(close)
        tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
        atr = pd.Series(tr, index=g.index).rolling(14, min_periods=1).mean()

        direction = np.sign(delta.fillna(0.0))
        obv = (vol * direction).cumsum().astype(np.int64)

        g["indicator_id"] = g.get("indicator_id", pd.Series(np.arange(len(g), dtype=np.int64), index=g.index))
        g["sma_20"] = g["sma_20"].fillna(sma_20) if "sma_20" in g.columns else sma_20
        g["ema_12"] = g["ema_12"].fillna(ema_12) if "ema_12" in g.columns else ema_12
        g["ema_26"] = g["ema_26"].fillna(ema_26) if "ema_26" in g.columns else ema_26
        g["macd"] = g["macd"].fillna(macd) if "macd" in g.columns else macd
        g["macd_signal"] = g["macd_signal"].fillna(macd_signal) if "macd_signal" in g.columns else macd_signal
        g["macd_hist"] = g["macd_hist"].fillna(macd_hist) if "macd_hist" in g.columns else macd_hist
        g["bollinger_upper"] = g["bollinger_upper"].fillna(boll_up) if "bollinger_upper" in g.columns else boll_up
        g["bollinger_lower"] = g["bollinger_lower"].fillna(boll_low) if "bollinger_lower" in g.columns else boll_low
        g["bollinger_width"] = (
            g["bollinger_width"].fillna(pd.Series(boll_width, index=g.index))
            if "bollinger_width" in g.columns
            else boll_width
        )
        g["rsi"] = g["rsi"].fillna(pd.Series(rsi, index=g.index)) if "rsi" in g.columns else rsi
        g["atr"] = g["atr"].fillna(atr) if "atr" in g.columns else atr
        g["obv"] = g["obv"].fillna(obv) if "obv" in g.columns else obv
        g["date_continuity"] = g["date_continuity"].fillna(True) if "date_continuity" in g.columns else True
        g["two_crows"] = g["two_crows"].fillna(False) if "two_crows" in g.columns else False
        frames.append(g)

    return pd.concat(frames, ignore_index=True)


def _fill_missing_indicators_selectively(df: pd.DataFrame) -> pd.DataFrame:
    """Only compute fallback OHLCV indicators for the subset of stocks that actually have missing indicator rows."""
    if df.empty:
        return df
    na_mask = df["rsi"].isna() | df["macd"].isna() | df["sma_20"].isna()
    if not na_mask.any():
        return df
    missing_sids = df.loc[na_mask, "stock_id"].unique()
    if len(missing_sids) == df["stock_id"].nunique():
        return compute_indicators_from_ohlcv(df)
    sub_mask = df["stock_id"].isin(missing_sids)
    fixed_sub = compute_indicators_from_ohlcv(df.loc[sub_mask].copy())
    return (
        pd.concat([df.loc[~sub_mask], fixed_sub], ignore_index=True)
        .sort_values(["stock_id", "datetime"], ascending=[True, True])
        .reset_index(drop=True)
    )


class DataLoader:
    """Loads historical indicator and OHLCV price data from PostgreSQL in memory-controlled chunks."""

    _LATEST_HISTORY_CACHE: Dict[Tuple[Any, ...], Tuple[Tuple[Any, ...], pd.DataFrame]] = {}

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.db = db_manager or DatabaseManager(self.settings.database)
        self._schema_info = None

    @property
    def schema_info(self) -> dict:
        if self._schema_info is None:
            self._schema_info = self.db.resolve_schema_info()
        return self._schema_info

    def get_available_stock_ids(
        self,
        start_date: Optional[str] = None,
        min_rows: int = 250,
        limit: Optional[int] = None,
        xtb_only: bool = True,
    ) -> List[int]:
        """Fetch stock_ids that have at least `min_rows` records since `start_date`
        and belong to the tradable XTB cash stocks universe (`xtb_cash_stocks.json`).
        """
        ind_table = self.schema_info["indicator_table"]
        price_table = self.schema_info["price_table"]
        price_date_col = self.schema_info["price_date_col"]
        xtb_tickers = get_xtb_tradable_tickers_list(exclude_close_only=True) if xtb_only else []

        for tbl, dt_col in [(price_table, price_date_col), (ind_table, "datetime")]:
            where_clauses = []
            params: dict = {"min_rows": min_rows}
            if start_date:
                where_clauses.append(f"t.{dt_col} >= :start_date")
                params["start_date"] = start_date
            if xtb_tickers:
                where_clauses.append("UPPER(s.ticker) = ANY(:xtb_tickers)")
                params["xtb_tickers"] = xtb_tickers

            where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
            limit_sql = "LIMIT :limit" if limit else ""
            if limit:
                params["limit"] = int(limit)

            query = text(
                f"""
                SELECT t.stock_id
                FROM {tbl} t
                JOIN stocks s ON s.stock_id = t.stock_id
                {where_sql}
                GROUP BY t.stock_id
                HAVING COUNT(*) >= :min_rows
                ORDER BY t.stock_id ASC
                {limit_sql}
                """
            )
            with self.db.connection() as conn:
                rows = conn.execute(query, params).fetchall()
            stock_ids = [int(r[0]) for r in rows]
            if stock_ids:
                return stock_ids

        # Fallback without XTB filter only if DB has no matching XTB tickers (e.g. synthetic test DB)
        if xtb_only and xtb_tickers:
            return self.get_available_stock_ids(
                start_date=start_date,
                min_rows=min_rows,
                limit=limit,
                xtb_only=False,
            )

        return []

    def resolve_valid_stock_ids(
        self,
        requested_ids: Optional[Sequence[int]],
        fallback_limit: Optional[int] = None,
        xtb_only: bool = True,
    ) -> List[int]:
        """Verify if `requested_ids` exist in `stock_prices` or `technical_indicators`.
        If none of the requested IDs have price records (e.g., stock_id=1 does not exist in DB),
        raises a clear ValueError listing valid stock_ids and tickers available in the database.
        """
        price_table = self.schema_info["price_table"]
        ind_table = self.schema_info["indicator_table"]

        if requested_ids:
            req_list = [int(x) for x in requested_ids]
            with self.db.connection() as conn:
                rows = conn.execute(
                    text(
                        f"SELECT DISTINCT stock_id FROM {price_table} WHERE stock_id = ANY(:sids) "
                        f"UNION SELECT DISTINCT stock_id FROM {ind_table} WHERE stock_id = ANY(:sids)"
                    ),
                    {"sids": req_list},
                ).fetchall()
            valid = sorted(int(r[0]) for r in rows)
            if valid:
                return valid

            # Lookup top 8 available stocks with price data to show a helpful message
            with self.db.connection() as conn:
                sample_rows = conn.execute(
                    text(
                        f"""
                        SELECT s.stock_id, s.ticker, COUNT(*) AS rows_cnt
                        FROM {price_table} p
                        JOIN stocks s ON s.stock_id = p.stock_id
                        GROUP BY s.stock_id, s.ticker
                        HAVING COUNT(*) >= 35
                        ORDER BY s.stock_id ASC
                        LIMIT 8
                        """
                    )
                ).fetchall()
            if sample_rows:
                examples = ", ".join(f"{r[1]} (stock_id={r[0]})" for r in sample_rows)
                raise ValueError(
                    f"No price/indicator history found for stock_id={req_list}. "
                    f"Available stocks with data include: {examples}"
                )
            raise ValueError(
                f"No historical price records found in PostgreSQL for stock_id={req_list}. "
                f"Run 'POST /stocks/fetch' and 'POST /stocks/prices' first."
            )

        avail = self.get_available_stock_ids(
            start_date=None,
            min_rows=35,
            limit=fallback_limit,
            xtb_only=xtb_only,
        )
        return avail

    def load_stock_metadata(self, stock_ids: Optional[Sequence[int]] = None) -> pd.DataFrame:
        """Load stock descriptive attributes (sector, industry, market, ticker) from stocks table."""
        where_sql = ""
        params: dict = {}
        if stock_ids:
            where_sql = "WHERE s.stock_id = ANY(:stock_ids)"
            params["stock_ids"] = list(stock_ids)

        query = text(
            f"""
            SELECT
                s.stock_id,
                s.ticker,
                COALESCE(s.sector, 'UNKNOWN') AS sector,
                COALESCE(s.market, 'UNKNOWN') AS market
            FROM stocks s
            {where_sql}
            ORDER BY s.stock_id ASC
            """
        )
        with self.db.connection() as conn:
            df = pd.read_sql(query, conn, params=params)
        return df

    def build_select_query(
        self,
        filter_by_stock_ids: bool = False,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> str:
        """Construct the SQL query joining stock_prices with technical_indicators (LEFT JOIN on date)
        so stocks that have prices in `stock_prices` work even if `technical_indicators` has not yet been calculated
        or if timestamps differ by time-of-day.
        """
        ind_table = self.schema_info["indicator_table"]
        price_table = self.schema_info["price_table"]
        price_date_col = self.schema_info["price_date_col"]

        conditions = []
        if filter_by_stock_ids:
            conditions.append("p.stock_id = ANY(:stock_ids)")
        if start_date:
            conditions.append(f"p.{price_date_col} >= :start_date")
        if end_date:
            conditions.append(f"p.{price_date_col} <= :end_date")

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        return f"""
            SELECT
                COALESCE(i.indicator_id, p.price_id) AS indicator_id,
                p.stock_id,
                p.{price_date_col} AS datetime,
                i.atr,
                i.bollinger_lower,
                i.bollinger_upper,
                i.bollinger_width,
                COALESCE(i.date_continuity, TRUE) AS date_continuity,
                i.ema_12,
                i.ema_26,
                i.macd,
                i.macd_hist,
                i.macd_signal,
                i.obv,
                i.rsi,
                i.sma_20,
                COALESCE(i.two_crows, FALSE) AS two_crows,
                p.open,
                p.high,
                p.low,
                p.close,
                p.volume
            FROM {price_table} p
            LEFT JOIN {ind_table} i
                ON i.stock_id = p.stock_id
                AND i.datetime = p.{price_date_col}
            {where_clause}
            ORDER BY p.stock_id ASC, p.{price_date_col} ASC
        """

    def iter_chunks_by_stock_batches(
        self,
        stock_ids: Sequence[int],
        batch_size: Optional[int] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Yield DataFrames chunk by chunk, grouped by batches of stock_id.
        Automatically fills in any missing technical indicator columns from OHLCV prices.
        """
        b_size = batch_size or max(500, self.settings.database.stock_batch_size)
        sql = text(
            self.build_select_query(
                filter_by_stock_ids=True,
                start_date=start_date,
                end_date=end_date,
            )
        )
        stock_list = [int(s) for s in stock_ids]
        with self.db.connection() as conn:
            for idx in range(0, len(stock_list), b_size):
                batch_ids = stock_list[idx : idx + b_size]
                params: dict = {"stock_ids": batch_ids}
                if start_date:
                    params["start_date"] = start_date
                if end_date:
                    params["end_date"] = end_date

                chunk_df = pd.read_sql(sql, conn, params=params)

                if not chunk_df.empty:
                    chunk_df["datetime"] = pd.to_datetime(chunk_df["datetime"])
                    chunk_df = _fill_missing_indicators_selectively(chunk_df)
                    yield chunk_df

    def iter_chunks_by_date_range(
        self,
        date_ranges: Sequence[tuple[str, str]],
        stock_ids: Optional[Sequence[int]] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Yield DataFrames chunk by chunk for specified (start_date, end_date) intervals."""
        has_stocks = stock_ids is not None and len(stock_ids) > 0
        sql = text(
            self.build_select_query(
                filter_by_stock_ids=has_stocks,
                start_date="placeholder",
                end_date="placeholder",
            )
        )
        with self.db.connection() as conn:
            for start_dt, end_dt in date_ranges:
                params: dict = {"start_date": start_dt, "end_date": end_dt}
                if has_stocks:
                    params["stock_ids"] = [int(s) for s in stock_ids]  # type: ignore[arg-type]
                chunk_df = pd.read_sql(sql, conn, params=params)
                if not chunk_df.empty:
                    chunk_df["datetime"] = pd.to_datetime(chunk_df["datetime"])
                    chunk_df = _fill_missing_indicators_selectively(chunk_df)
                    yield chunk_df

    def load_data(
        self,
        stock_ids: Optional[Sequence[int]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_stocks: Optional[int] = None,
        batch_size: Optional[int] = None,
        xtb_only: bool = True,
    ) -> pd.DataFrame:
        """Load dataset in controlled chunks and log summary statistics."""
        eff_start = start_date if start_date is not None else self.settings.data.start_date
        eff_end = end_date if end_date is not None else self.settings.data.end_date
        eff_max_stocks = max_stocks if max_stocks is not None else self.settings.data.max_stocks

        if stock_ids is None:
            stock_ids = self.get_available_stock_ids(
                start_date=eff_start,
                min_rows=self.settings.data.min_history_rows,
                limit=eff_max_stocks,
                xtb_only=xtb_only,
            )

        if not stock_ids:
            logger.warning("No stocks matched the query criteria.")
            return pd.DataFrame()

        chunks: List[pd.DataFrame] = []
        total_rows = 0
        for chunk in self.iter_chunks_by_stock_batches(
            stock_ids=stock_ids,
            batch_size=batch_size,
            start_date=eff_start,
            end_date=eff_end,
        ):
            total_rows += len(chunk)
            chunks.append(chunk)

        if not chunks:
            logger.warning("Loaded 0 records from PostgreSQL.")
            return pd.DataFrame()

        df = pd.concat(chunks, ignore_index=True)
        min_dt = df["datetime"].min().strftime("%Y-%m-%d")
        max_dt = df["datetime"].max().strftime("%Y-%m-%d")
        n_stocks = df["stock_id"].nunique()

        logger.info("Loaded %s records", f"{len(df):,}")
        logger.info("Stocks: %s", f"{n_stocks:,}")
        logger.info("Date range: %s - %s", min_dt, max_dt)
        return df

    def load_latest_stock_history(
        self,
        stock_ids: Optional[Sequence[int]] = None,
        lookback_days: int = 120,
        batch_size: Optional[int] = None,
        fallback_limit: Optional[int] = None,
        xtb_only: bool = True,
    ) -> pd.DataFrame:
        """Load recent history for one or many stocks to run inference/prediction.
        Uses a single B-tree indexed SQL query joining `stock_prices`, `stocks`, and `technical_indicators`,
        plus an in-memory freshness-checked cache.
        """
        price_table = self.schema_info["price_table"]
        ind_table = self.schema_info["indicator_table"]
        price_date_col = self.schema_info["price_date_col"]

        if stock_ids:
            valid_ids = self.resolve_valid_stock_ids(
                stock_ids,
                fallback_limit=fallback_limit,
                xtb_only=xtb_only,
            )
        else:
            valid_ids = self.get_available_stock_ids(
                start_date=None,
                min_rows=35,
                limit=fallback_limit,
                xtb_only=xtb_only,
            )
        if not valid_ids:
            return pd.DataFrame()

        eff_lookback = max(int(lookback_days), 140)
        cache_key = (tuple(sorted(valid_ids)), eff_lookback, bool(xtb_only))

        with self.db.connection() as conn:
            state_row = conn.execute(
                text(
                    f"""
                    SELECT
                        (SELECT MAX({price_date_col}) FROM {price_table} WHERE stock_id = ANY(:sids)) AS max_p_dt,
                        (SELECT MAX(datetime) FROM {ind_table} WHERE stock_id = ANY(:sids)) AS max_i_dt
                    """
                ),
                {"sids": valid_ids},
            ).fetchone()
        if not state_row or state_row[0] is None:
            return pd.DataFrame()

        db_version_token = (str(state_row[0]), str(state_row[1]))
        cached_entry = DataLoader._LATEST_HISTORY_CACHE.get(cache_key)
        if cached_entry is not None and cached_entry[0] == db_version_token:
            return cached_entry[1].copy()

        max_dt = pd.Timestamp(state_row[0])
        cutoff_dt = (max_dt - pd.Timedelta(days=eff_lookback)).strftime("%Y-%m-%d")
        end_dt = (max_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        sql = text(
            f"""
            SELECT
                COALESCE(i.indicator_id, p.price_id) AS indicator_id,
                p.stock_id,
                s.ticker,
                COALESCE(s.short_name, s.long_name, s.ticker) AS name,
                p.{price_date_col} AS datetime,
                i.atr,
                i.bollinger_lower,
                i.bollinger_upper,
                i.bollinger_width,
                COALESCE(i.date_continuity, TRUE) AS date_continuity,
                i.ema_12,
                i.ema_26,
                i.macd,
                i.macd_hist,
                i.macd_signal,
                i.obv,
                i.rsi,
                i.sma_20,
                COALESCE(i.two_crows, FALSE) AS two_crows,
                p.open,
                p.high,
                p.low,
                p.close,
                p.volume
            FROM {price_table} p
            JOIN stocks s ON s.stock_id = p.stock_id
            LEFT JOIN {ind_table} i
                ON i.stock_id = p.stock_id
                AND i.datetime = p.{price_date_col}
            WHERE p.stock_id = ANY(:stock_ids)
              AND p.{price_date_col} >= :start_date
              AND p.{price_date_col} <= :end_date
            ORDER BY p.stock_id ASC, p.{price_date_col} ASC
            """
        )
        with self.db.connection() as conn:
            df = pd.read_sql(
                sql,
                conn,
                params={"stock_ids": valid_ids, "start_date": cutoff_dt, "end_date": end_dt},
            )

        if not df.empty:
            df["datetime"] = pd.to_datetime(df["datetime"])
            if "ticker" in df.columns and "name" in df.columns:
                unique_pairs = df[["ticker", "name"]].drop_duplicates()
                enriched_map = {
                    str(r["ticker"]): enrich_company_name_from_xtb(str(r["ticker"]), str(r["name"]))
                    for r in unique_pairs.to_dict(orient="records")
                }
                df["name"] = df["ticker"].map(lambda t: enriched_map.get(str(t), str(t)))
            df = _fill_missing_indicators_selectively(df)
            if len(DataLoader._LATEST_HISTORY_CACHE) >= 8:
                DataLoader._LATEST_HISTORY_CACHE.clear()
            DataLoader._LATEST_HISTORY_CACHE[cache_key] = (db_version_token, df)
        return df.copy()
