import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Exchange suffix mapping from XTB symbol suffix to Yahoo Finance / DB ticker suffixes
XTB_SUFFIX_TO_DB_SUFFIXES: Dict[str, List[str]] = {
    "US": ["", ".US"],
    "PL": [".WA", ".PL"],
    "UK": [".L", ".IL", ".UK"],
    "DE": [".DE", ".F"],
    "FR": [".PA", ".FR"],
    "NL": [".AS", ".NL"],
    "ES": [".MC", ".ES"],
    "IT": [".MI", ".IT"],
    "SE": [".ST", ".SE"],
    "CH": [".SW", ".CH"],
    "NO": [".OL", ".NO"],
    "DK": [".CO", ".DK"],
    "FI": [".HE", ".FI"],
    "BE": [".BR", ".BE"],
    "PT": [".LS", ".PT"],
    "CZ": [".PR", ".CZ"],
}

_CACHED_XTB_MAP: Optional[Dict[str, Dict[str, str]]] = None


def _candidate_json_paths() -> List[Path]:
    here = Path(__file__).resolve()
    return [
        here.parents[4] / "test" / "xtb_cash_stocks.json" if len(here.parents) >= 5 else Path("test/xtb_cash_stocks.json"),
        here.parent / "xtb_tradable_map.json",
        here.parents[2] / "data" / "xtb_cash_stocks.json",
        here.parents[2] / "data" / "xtb_tradable_map.json",
        Path("/app/data/xtb_cash_stocks.json"),
        Path("/app/data/xtb_tradable_map.json"),
        Path("test/xtb_cash_stocks.json"),
    ]


def map_xtb_symbol_to_db_tickers(symbol: str) -> List[str]:
    """Convert an XTB cash stock symbol (e.g. 'AAPL.US', 'BRK_B.US', 'CDR.PL', '12DA.DE')
    into candidate database/Yahoo Finance ticker strings.
    Note: Bare tickers without an exchange suffix in PostgreSQL are US exchange stocks,
    so only '.US' (or bare XTB symbols) map to bare DB tickers.
    """
    sym = str(symbol or "").upper().strip()
    if not sym:
        return []
    candidates: List[str] = [sym]
    if "." not in sym:
        candidates.append(sym.replace("_", "-"))
        return list(dict.fromkeys(candidates))

    base, suffix = sym.rsplit(".", 1)
    base_dash = base.replace("_", "-")
    base_dot = base.replace("_", ".")

    for db_sfx in XTB_SUFFIX_TO_DB_SUFFIXES.get(suffix, [f".{suffix}"]):
        if db_sfx == "":
            candidates.extend([base, base_dash, base_dot])
        else:
            candidates.extend([f"{base}{db_sfx}", f"{base_dash}{db_sfx}"])

    return list(dict.fromkeys(candidates))


def load_xtb_tradable_universe(exclude_close_only: bool = True) -> Dict[str, Dict[str, str]]:
    """Load `xtb_cash_stocks.json` (or compact `xtb_tradable_map.json`) and return a mapping:
        `{db_ticker: {"xtb_symbol": ..., "company_name": ..., "currency": ..., "market": ...}}`
    for all tradable XTB cash stocks.
    """
    global _CACHED_XTB_MAP
    if _CACHED_XTB_MAP is not None and exclude_close_only:
        return _CACHED_XTB_MAP

    for path in _candidate_json_paths():
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Case 1: Pre-built compact dictionary map {db_ticker: {"xtb_symbol": ..., "company_name": ...}}
            if isinstance(data, dict):
                out_map: Dict[str, Dict[str, str]] = {}
                for k, v in data.items():
                    if exclude_close_only and v.get("close_only", False):
                        continue
                    out_map[str(k).upper().strip()] = v
                if exclude_close_only:
                    _CACHED_XTB_MAP = out_map
                return out_map

            # Case 2: Raw xtb_cash_stocks.json list of instrument objects
            if isinstance(data, list):
                out_map = {}
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    close_only = bool(item.get("closeOnly", False))
                    if exclude_close_only and close_only:
                        continue
                    sym = str(item.get("symbol") or "").upper().strip()
                    if not sym:
                        continue
                    company_name = str(
                        item.get("companyName")
                        or item.get("displayName")
                        or item.get("description")
                        or item.get("friendlyName")
                        or sym
                    ).strip()
                    meta = {
                        "xtb_symbol": sym,
                        "company_name": company_name,
                        "currency": str(item.get("currencyCode") or ""),
                        "market": str(item.get("stockMarket") or item.get("instrumentCountryName") or ""),
                        "close_only": close_only,
                    }
                    for cand_ticker in map_xtb_symbol_to_db_tickers(sym):
                        # Prefer direct .US or primary match if already present
                        if cand_ticker not in out_map or sym.endswith(".US"):
                            out_map[cand_ticker] = meta

                if exclude_close_only and out_map:
                    _CACHED_XTB_MAP = out_map
                return out_map
        except Exception:
            continue

    return {}


def get_xtb_tradable_tickers_list(exclude_close_only: bool = True) -> List[str]:
    """Return sorted list of DB tickers that correspond to tradable XTB cash stocks."""
    return sorted(load_xtb_tradable_universe(exclude_close_only=exclude_close_only).keys())


def enrich_company_name_from_xtb(ticker: str, current_name: Optional[str]) -> str:
    """Return the XTB companyName when the database name is missing, '\\N', or identical to the bare ticker."""
    t_clean = str(ticker or "").upper().strip()
    cur = str(current_name or "").strip()
    universe = load_xtb_tradable_universe(exclude_close_only=True)
    xtb_meta = universe.get(t_clean)
    if xtb_meta:
        xtb_comp = xtb_meta.get("company_name") or ""
        if xtb_comp and (not cur or cur == "\\N" or cur.upper() == t_clean or cur.startswith("ID#")):
            return xtb_comp
    return cur if (cur and cur != "\\N") else t_clean


def filter_dataframe_to_xtb_universe(df: "Any", exclude_close_only: bool = True) -> "Any":
    """If `df` has a `ticker` column and overlaps with the XTB tradable universe,
    filter `df` to only tradable XTB stocks and enrich missing company names.
    """
    if df is None or getattr(df, "empty", True) or "ticker" not in df.columns:
        return df
    universe = load_xtb_tradable_universe(exclude_close_only=exclude_close_only)
    if not universe:
        return df
    upper_tickers = df["ticker"].astype(str).str.upper().str.strip()
    in_xtb_mask = upper_tickers.isin(universe)
    if not in_xtb_mask.any():
        return df
    filtered = df.loc[in_xtb_mask].copy().reset_index(drop=True)
    if "name" in filtered.columns:
        unique_pairs = filtered[["ticker", "name"]].drop_duplicates()
        enriched_map = {
            str(r["ticker"]): enrich_company_name_from_xtb(str(r["ticker"]), str(r["name"]))
            for r in unique_pairs.to_dict(orient="records")
        }
        filtered["name"] = filtered["ticker"].map(lambda t: enriched_map.get(str(t), str(t)))
    return filtered
