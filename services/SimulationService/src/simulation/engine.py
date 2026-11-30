import inspect
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config.settings import (
    DEFAULT_THRESHOLDS,
    Settings,
    describe_all_categories,
    format_category_label,
    load_settings,
    logger,
    normalize_thresholds,
)
from src.simulation.models_support import (
    MODEL_DISPLAY_NAMES,
    SimulationDataLoader,
    build_model_pipeline,
    engineer_simulation_features,
    extract_pipeline_predictions,
    is_classification_model,
)
from src.simulation.tax_engine import DeductionConfig, TaxAndFeeLedger
from src.simulation.xtb_universe import filter_dataframe_to_xtb_universe


def compute_capped_diversified_weights(
    raw_scores: Sequence[float],
    volatilities: Sequence[float],
    allocation_mode: str = "weighted",
    max_allocation_pct: float = 25.0,
) -> np.ndarray:
    """Compute diversified portfolio weights across `N` selected positions with a strict per-stock cap.

    - Supports `allocation_mode` in (`"weighted"`, `"equal"`, `"inverse_volatility"`).
    - No single stock can exceed `max_weight = clamp(max_allocation_pct / 100.0, 0.01, 1.0)`.
    - If `N * max_weight < 1.0` (e.g. only 1 or 2 stocks qualify and `max_allocation_pct == 25%`),
      each stock receives at most `max_weight` (25%) and the remaining capital stays safely in cash.
    """
    n = len(raw_scores)
    if n == 0:
        return np.array([], dtype=np.float64)

    max_w = float(np.clip(float(max_allocation_pct) / 100.0, 0.01, 1.0))
    mode = str(allocation_mode or "weighted").lower().strip()

    scores = np.maximum(np.asarray(raw_scores, dtype=np.float64), 1e-5)
    vols = np.maximum(np.asarray(volatilities, dtype=np.float64), 0.005)

    if mode == "equal":
        base = np.ones(n, dtype=np.float64)
    elif mode in ("inverse_volatility", "risk_adjusted", "inv_vol"):
        base = scores / vols
    else:
        base = scores

    base_sum = float(np.sum(base))
    if base_sum <= 1e-12:
        weights = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        weights = base / base_sum

    capped_mask = np.zeros(n, dtype=bool)
    for _ in range(n + 2):
        over = (weights > max_w + 1e-9) & (~capped_mask)
        if not np.any(over):
            break
        weights[over] = max_w
        capped_mask[over] = True
        uncapped = ~capped_mask
        if not np.any(uncapped):
            break
        remaining_budget = max(0.0, 1.0 - float(np.sum(weights[capped_mask])))
        uncapped_base = base[uncapped]
        uncapped_sum = float(np.sum(uncapped_base))
        if uncapped_sum > 1e-12:
            weights[uncapped] = remaining_budget * (uncapped_base / uncapped_sum)
        else:
            weights[uncapped] = remaining_budget / float(np.sum(uncapped))

    weights = np.minimum(weights, max_w)
    return weights


MODEL_COST_WEIGHTS: Dict[str, float] = {
    "dummy": 0.4,
    "momentum_baseline": 0.5,
    "mean_reversion_baseline": 0.5,
    "linear_regression": 0.8,
    "ridge": 0.8,
    "lasso": 1.0,
    "elastic_net": 1.0,
    "bayesian_ridge": 1.0,
    "huber": 1.4,
    "sgd_regressor": 1.0,
    "random_forest": 3.0,
    "extra_trees": 2.8,
    "hist_gradient_boosting": 2.5,
    "xgboost": 2.8,
    "lightgbm": 2.2,
    "catboost": 4.2,
    "mlp_regressor": 3.5,
    "voting_regressor": 5.5,
    "dummy_classifier": 0.4,
    "logistic_regression": 1.5,
    "sgd_classifier": 1.4,
    "random_forest_clf": 3.2,
    "extra_trees_clf": 3.0,
    "hist_gradient_boosting_clf": 3.5,
    "xgboost_clf": 4.5,
    "lightgbm_clf": 3.8,
    "catboost_clf": 5.5,
    "mlp_classifier": 4.0,
    "voting_classifier": 7.5,
}


def _invoke_progress_cb(
    cb: Optional[Callable[..., None]],
    pct: int,
    msg: str,
    partial_simulation: Optional[Dict[str, Any]] = None,
) -> None:
    if cb is None:
        return
    try:
        sig = inspect.signature(cb)
        params = list(sig.parameters.values())
        accepts_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        if accepts_varargs or len(params) >= 3:
            cb(pct, msg, partial_simulation)
        else:
            cb(pct, msg)
    except TypeError:
        cb(pct, msg)


class MarketSimulator:
    """Runs walk-forward historical trading simulations across one or all 29 prediction methods
    plus a Buy & Hold Benchmark, incorporating capital gains taxes (Belka / custom %, loss-offset tax shield
    or per-trade), broker commissions (% + min fee), bid-ask spread / slippage, FX fees, and fixed deductions.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        models_dir: Optional[Path] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.models_dir = Path(models_dir or self.settings.models_dir)

    def discover_persisted_models(self, horizon: int) -> Dict[str, Path]:
        found: Dict[str, Path] = {}
        if not self.models_dir.exists():
            return found
        h_dir = self.models_dir / f"horizon_{int(horizon)}d"
        if h_dir.exists():
            for sub in sorted(h_dir.iterdir()):
                if sub.is_dir() and (sub / "model.joblib").exists():
                    found[sub.name.lower()] = sub
        for sub in sorted(self.models_dir.iterdir()):
            if sub.is_dir() and not sub.name.startswith("horizon_") and (sub / "model.joblib").exists():
                key = sub.name.lower()
                if key not in found:
                    found[key] = sub
        return found

    def get_all_model_keys(self) -> List[str]:
        return list(dict.fromkeys([k.lower().strip() for k in (self.settings.models + self.settings.classification_models)]))

    def _predict_for_simulation_frame(
        self,
        model_key: str,
        train_df: pd.DataFrame,
        sim_df: pd.DataFrame,
        feature_cols: List[str],
        horizon: int,
        thresholds: Sequence[float],
        persisted_map: Dict[str, Path],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate (predicted_returns, predicted_categories) on `sim_df` for `model_key`.
        Always fits strictly on `train_df` (pre-simulation dates) when `train_df` has sufficient rows
        so there is zero lookahead leakage into the simulation window; falls back to persisted artifact if needed.
        """
        eff_t = normalize_thresholds(thresholds)
        target_col = f"target_{int(horizon)}d"

        if len(train_df) >= 12:
            # Cap training rows to a recent window so fitting 29 models stays fast and responsive
            max_rows = 12000 if model_key not in ("voting_classifier", "catboost_clf", "xgboost_clf", "voting_regressor", "catboost") else 8000
            fit_df = train_df.tail(max_rows) if len(train_df) > max_rows else train_df
            X_tr = fit_df[feature_cols]
            y_tr = fit_df[target_col]
            eff_params: Optional[Dict[str, Any]] = None
            if len(X_tr) <= len(feature_cols) and model_key in ("linear_regression", "linear", "huber", "sgd_regressor"):
                eff_params = {"alpha": max(1.0, float(len(feature_cols)) / max(1, len(X_tr)))}
            pipeline = build_model_pipeline(
                model_key=model_key,
                params=eff_params,
                random_state=42,
                thresholds=eff_t,
                horizon=horizon,
            )
            pipeline.fit(X_tr, y_tr)
            return extract_pipeline_predictions(pipeline, sim_df[feature_cols], thresholds=eff_t)

        if model_key in persisted_map:
            m_dir = persisted_map[model_key]
            pipeline = joblib.load(m_dir / "model.joblib")
            meta_path = m_dir / "metadata.json"
            used_cols = feature_cols
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if "features" in meta and all(c in sim_df.columns for c in meta["features"]):
                    used_cols = list(meta["features"])
            return extract_pipeline_predictions(pipeline, sim_df[used_cols], thresholds=eff_t)

        raise ValueError(f"Insufficient training rows ({len(train_df)}) to fit '{model_key}' for simulation.")

    @staticmethod
    def _resolve_stop_take_exit(
        entry_price: float,
        raw_exit_price: float,
        fwd_min_low: float,
        fwd_max_high: float,
        stop_loss_pct: Optional[float],
        take_profit_pct: Optional[float],
        horizon: int,
        direction: int = 1,
    ) -> Tuple[float, str]:
        """Check if stop-loss or take-profit was triggered within the holding horizon for LONG (direction >= 0) or SHORT (direction < 0)."""
        if entry_price <= 0:
            return raw_exit_price, f"Horizon {horizon}d"

        if direction >= 0:
            if stop_loss_pct is not None and stop_loss_pct > 0.0:
                sl_price = entry_price * (1.0 - (float(stop_loss_pct) / 100.0))
                if pd.notna(fwd_min_low) and float(fwd_min_low) <= sl_price:
                    return float(sl_price), f"Stop-Loss (-{float(stop_loss_pct):.1f}%)"

            if take_profit_pct is not None and take_profit_pct > 0.0:
                tp_price = entry_price * (1.0 + (float(take_profit_pct) / 100.0))
                if pd.notna(fwd_max_high) and float(fwd_max_high) >= tp_price:
                    return float(tp_price), f"Take-Profit (+{float(take_profit_pct):.1f}%)"
        else:
            # SHORT position: upward price spike hits Stop-Loss; downward price drop hits Take-Profit
            if stop_loss_pct is not None and stop_loss_pct > 0.0:
                sl_price = entry_price * (1.0 + (float(stop_loss_pct) / 100.0))
                if pd.notna(fwd_max_high) and float(fwd_max_high) >= sl_price:
                    return float(sl_price), f"Short Stop-Loss (-{float(stop_loss_pct):.1f}%)"

            if take_profit_pct is not None and take_profit_pct > 0.0:
                tp_price = entry_price * (1.0 - (float(take_profit_pct) / 100.0))
                if pd.notna(fwd_min_low) and float(fwd_min_low) <= tp_price:
                    return float(tp_price), f"Short Take-Profit (+{float(take_profit_pct):.1f}%)"

        return float(raw_exit_price), f"Horizon {horizon}d"

    def _simulate_single_method(
        self,
        model_key: str,
        sim_df_with_preds: pd.DataFrame,
        rebalance_dates: List[pd.Timestamp],
        initial_capital: float,
        horizon: int,
        deduction_cfg: DeductionConfig,
        simulation_mode: str = "portfolio",
        allocation_mode: str = "weighted",
        max_allocation_pct: float = 25.0,
        ranking_horizon: str = "combined_1d_2d",
        round_whole_shares: bool = True,
        filter_unprofitable_after_fees: bool = True,
        top_k: int = 5,
        min_predicted_return_pct: float = 0.0,
        min_predicted_category: int = 1,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        allow_short: bool = False,
        is_buy_and_hold: bool = False,
        thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    ) -> Dict[str, Any]:
        """Execute chronological trading simulation for a single method (or Buy & Hold benchmark)."""
        ledger = TaxAndFeeLedger(deduction_cfg)
        gross_capital = float(initial_capital)
        net_capital = float(initial_capital)

        equity_curve: List[Dict[str, Any]] = []
        trades: List[Dict[str, Any]] = []
        per_ticker_map: Dict[int, Dict[str, Any]] = {}

        model_name = MODEL_DISPLAY_NAMES.get(model_key, model_key)
        model_type = (
            "benchmark"
            if is_buy_and_hold
            else ("classification" if is_classification_model(model_key) else "regression")
        )
        min_ret_decimal = float(min_predicted_return_pct) / 100.0
        eff_t = normalize_thresholds(thresholds)
        num_cats = len(eff_t) + 1
        max_short_cat = max(1, num_cats + 1 - int(min_predicted_category))
        short_ret_cutoff = -abs(min_ret_decimal) if min_ret_decimal > 0.0 else -1e-6
        eff_max_alloc_pct = 100.0 if simulation_mode == "per_stock" else float(np.clip(float(max_allocation_pct), 5.0, 100.0))

        if rebalance_dates:
            first_dt_str = pd.Timestamp(rebalance_dates[0]).strftime("%Y-%m-%d")
            equity_curve.append(
                {
                    "date": first_dt_str,
                    "gross_equity": round(gross_capital, 2),
                    "net_equity": round(net_capital, 2),
                    "cumulative_tax": 0.0,
                    "cumulative_fees": 0.0,
                    "drawdown_pct": 0.0,
                }
            )

        peak_net_equity = net_capital
        max_drawdown_pct = 0.0
        step_net_returns: List[float] = []
        trade_seq = 0

        for step_dt in rebalance_dates:
            if net_capital <= 1.0:
                break

            day_slice = sim_df_with_preds[sim_df_with_preds["datetime"] == step_dt]
            if day_slice.empty:
                continue

            score_col = "ranking_score" if "ranking_score" in day_slice.columns else "predicted_return"

            if is_buy_and_hold:
                qualifying = day_slice.sort_values("stock_id", ascending=True).copy()
                qualifying["trade_direction"] = 1
                qualifying["abs_conviction_score"] = 0.01
                if simulation_mode == "portfolio":
                    qualifying = qualifying.head(max(1, int(top_k)))
            else:
                long_cond = (day_slice["predicted_return"] >= min_ret_decimal) & (
                    day_slice["predicted_category"] >= int(min_predicted_category)
                )
                if "predicted_return_1d" in day_slice.columns and ranking_horizon == "combined_1d_2d":
                    long_cond = long_cond & (day_slice["predicted_return_1d"] >= min(0.0, min_ret_decimal))

                if allow_short:
                    short_cond = (day_slice["predicted_return"] <= short_ret_cutoff) & (
                        day_slice["predicted_category"] <= max_short_cat
                    )
                    if "predicted_return_1d" in day_slice.columns and ranking_horizon == "combined_1d_2d":
                        short_cond = short_cond & (day_slice["predicted_return_1d"] <= max(0.0, short_ret_cutoff))
                    short_cond = short_cond & (~long_cond)
                    combined_cond = long_cond | short_cond
                    qualifying = day_slice[combined_cond].copy()
                    qualifying["trade_direction"] = np.where(long_cond[combined_cond], 1, -1)
                    qualifying["abs_conviction_score"] = np.abs(qualifying[score_col].to_numpy(dtype=np.float64))
                    qualifying = qualifying.sort_values("abs_conviction_score", ascending=False)
                else:
                    qualifying = day_slice[long_cond].copy()
                    qualifying["trade_direction"] = 1
                    qualifying["abs_conviction_score"] = np.maximum(
                        qualifying[score_col].to_numpy(dtype=np.float64), 1e-5
                    )
                    qualifying = qualifying.sort_values(score_col, ascending=False)

                if simulation_mode == "portfolio":
                    qualifying = qualifying.head(max(1, int(top_k)))

            step_start_net = net_capital
            step_start_gross = gross_capital

            if not qualifying.empty:
                n_pos = len(qualifying)
                if is_buy_and_hold:
                    weights = np.full(n_pos, 1.0 / n_pos, dtype=np.float64)
                else:
                    pos_scores = qualifying["abs_conviction_score"].to_numpy(dtype=np.float64)
                    pos_vols = (
                        qualifying["volatility_20d"].fillna(0.02).to_numpy(dtype=np.float64)
                        if "volatility_20d" in qualifying.columns
                        else np.full(n_pos, 0.02, dtype=np.float64)
                    )
                    weights = compute_capped_diversified_weights(
                        raw_scores=pos_scores,
                        volatilities=pos_vols,
                        allocation_mode=allocation_mode,
                        max_allocation_pct=eff_max_alloc_pct,
                    )

                step_gross_pnl_sum = 0.0
                step_net_pnl_sum = 0.0
                exit_dt_str = pd.Timestamp(step_dt).strftime("%Y-%m-%d")

                for pos_idx, (_, row) in enumerate(qualifying.iterrows()):
                    w = float(weights[pos_idx])
                    alloc_net = step_start_net * w
                    alloc_gross = step_start_gross * w
                    if alloc_net <= 0.5:
                        continue

                    sid = int(row["stock_id"])
                    ticker_str = str(row.get("ticker", f"ID#{sid}"))
                    name_str = str(row.get("name", ticker_str))
                    entry_p = float(row["close"])
                    raw_exit_p = float(row["future_exit_close"])
                    fwd_low = float(row.get("forward_min_low", raw_exit_p))
                    fwd_high = float(row.get("forward_max_high", raw_exit_p))
                    pred_ret = float(row.get("predicted_return", 0.0))
                    trade_dir = int(row.get("trade_direction", 1))
                    side_str = "SHORT" if trade_dir < 0 else "LONG"

                    if not is_buy_and_hold and filter_unprofitable_after_fees:
                        est_shares, est_pre_tax_net = ledger.estimate_expected_pre_tax_net_pnl(
                            allocated_capital=alloc_net,
                            entry_price=entry_p,
                            expected_return=pred_ret,
                            round_whole_shares=round_whole_shares,
                            direction=trade_dir,
                        )
                        if est_shares <= 0.0 or est_pre_tax_net <= 0.0:
                            continue

                    if is_buy_and_hold:
                        resolved_exit_p, exit_reason = raw_exit_p, f"Hold {horizon}d"
                    else:
                        resolved_exit_p, exit_reason = self._resolve_stop_take_exit(
                            entry_price=entry_p,
                            raw_exit_price=raw_exit_p,
                            fwd_min_low=fwd_low,
                            fwd_max_high=fwd_high,
                            stop_loss_pct=stop_loss_pct,
                            take_profit_pct=take_profit_pct,
                            horizon=horizon,
                            direction=trade_dir,
                        )

                    breakdown = ledger.execute_round_trip(
                        allocated_capital=alloc_net,
                        entry_price=entry_p,
                        exit_price=resolved_exit_p,
                        direction=trade_dir,
                        round_whole_shares=(round_whole_shares and not is_buy_and_hold),
                    )
                    if breakdown.shares <= 0.0:
                        continue

                    raw_gross_pnl = breakdown.allocated_capital * breakdown.gross_return_pct
                    step_gross_pnl_sum += raw_gross_pnl
                    step_net_pnl_sum += breakdown.net_pnl

                    if pd.notna(row.get("future_exit_datetime")):
                        exit_dt_str = pd.Timestamp(row["future_exit_datetime"]).strftime("%Y-%m-%d")

                    trade_seq += 1
                    pred_ret = float(row.get("predicted_return", breakdown.gross_return_pct))
                    pred_cat = int(row.get("predicted_category", 3))

                    trades.append(
                        {
                            "trade_id": trade_seq,
                            "stock_id": sid,
                            "ticker": ticker_str,
                            "name": name_str,
                            "side": side_str,
                            "direction": trade_dir,
                            "model_key": model_key,
                            "model_name": model_name,
                            "entry_date": pd.Timestamp(step_dt).strftime("%Y-%m-%d"),
                            "exit_date": exit_dt_str,
                            "entry_price": breakdown.entry_raw_price,
                            "exit_price": breakdown.exit_raw_price,
                            "effective_entry_price": breakdown.entry_effective_price,
                            "effective_exit_price": breakdown.exit_effective_price,
                            "target_weight_pct": round(w * 100.0, 2),
                            "allocated_capital": round(breakdown.allocated_capital, 2),
                            "shares": int(breakdown.shares) if (round_whole_shares and not is_buy_and_hold) else round(breakdown.shares, 4),
                            "predicted_return": round(pred_ret, 6),
                            "predicted_return_pct": f"{pred_ret:+.2%}",
                            "predicted_price": round(entry_p * (1.0 + pred_ret), 4),
                            "predicted_category": pred_cat,
                            "category_label": format_category_label(pred_cat, thresholds=eff_t),
                            "actual_gross_return": round(breakdown.gross_return_pct, 6),
                            "actual_gross_return_pct": f"{breakdown.gross_return_pct:+.2%}",
                            "gross_pnl": round(breakdown.gross_pnl, 2),
                            "commission_cost": round(breakdown.total_commission, 2),
                            "slippage_cost": round(breakdown.total_slippage_cost, 2),
                            "fx_cost": round(breakdown.total_fx_cost, 2),
                            "fixed_fee_cost": round(breakdown.fixed_fee_cost, 2),
                            "tax_paid": round(breakdown.tax_paid, 2),
                            "total_deductions": round(
                                breakdown.total_commission
                                + breakdown.total_slippage_cost
                                + breakdown.total_fx_cost
                                + breakdown.fixed_fee_cost
                                + breakdown.tax_paid,
                                2,
                            ),
                            "net_pnl": round(breakdown.net_pnl, 2),
                            "net_return": round(breakdown.net_return_pct, 6),
                            "net_return_pct": f"{breakdown.net_return_pct:+.2%}",
                            "exit_reason": exit_reason,
                            "net_capital_after": round(step_start_net + step_net_pnl_sum, 2),
                        }
                    )

                    t_agg = per_ticker_map.setdefault(
                        sid,
                        {
                            "stock_id": sid,
                            "ticker": ticker_str,
                            "name": name_str,
                            "trades_count": 0,
                            "winning_trades": 0,
                            "losing_trades": 0,
                            "gross_pnl": 0.0,
                            "tax_paid": 0.0,
                            "commissions_paid": 0.0,
                            "slippage_cost": 0.0,
                            "fx_cost": 0.0,
                            "total_deductions": 0.0,
                            "net_pnl": 0.0,
                            "allocated_sum": 0.0,
                        },
                    )
                    t_agg["trades_count"] += 1
                    if breakdown.net_pnl > 0:
                        t_agg["winning_trades"] += 1
                    else:
                        t_agg["losing_trades"] += 1
                    t_agg["gross_pnl"] += breakdown.gross_pnl
                    t_agg["tax_paid"] += breakdown.tax_paid
                    t_agg["commissions_paid"] += breakdown.total_commission
                    t_agg["slippage_cost"] += breakdown.total_slippage_cost
                    t_agg["fx_cost"] += breakdown.total_fx_cost
                    t_agg["total_deductions"] += (
                        breakdown.total_commission
                        + breakdown.total_slippage_cost
                        + breakdown.total_fx_cost
                        + breakdown.fixed_fee_cost
                        + breakdown.tax_paid
                    )
                    t_agg["net_pnl"] += breakdown.net_pnl
                    t_agg["allocated_sum"] += alloc_net

                gross_capital = max(0.0, step_start_gross + step_gross_pnl_sum)
                net_capital = max(0.0, step_start_net + step_net_pnl_sum)
                step_ret = (net_capital - step_start_net) / max(step_start_net, 1e-8)
                step_net_returns.append(float(step_ret))
                curve_dt_str = exit_dt_str
            else:
                step_net_returns.append(0.0)
                curve_dt_str = pd.Timestamp(step_dt).strftime("%Y-%m-%d")

            if net_capital > peak_net_equity:
                peak_net_equity = net_capital
            dd_pct = ((peak_net_equity - net_capital) / peak_net_equity) * 100.0 if peak_net_equity > 0 else 0.0
            if dd_pct > max_drawdown_pct:
                max_drawdown_pct = dd_pct

            total_fees_so_far = (
                ledger.total_commissions_paid
                + ledger.total_slippage_cost
                + ledger.total_fx_cost
                + ledger.total_fixed_fees
            )
            equity_curve.append(
                {
                    "date": curve_dt_str,
                    "gross_equity": round(gross_capital, 2),
                    "net_equity": round(net_capital, 2),
                    "cumulative_tax": round(ledger.total_tax_paid, 2),
                    "cumulative_fees": round(total_fees_so_far, 2),
                    "drawdown_pct": round(dd_pct, 2),
                }
            )

        # End-of-simulation tax settlement if tax_mode == 'end_of_simulation'
        settlement_tax = ledger.settle_end_of_simulation_tax()
        if settlement_tax > 0.0:
            net_capital = max(0.0, net_capital - settlement_tax)
            if equity_curve:
                equity_curve[-1]["net_equity"] = round(net_capital, 2)
                equity_curve[-1]["cumulative_tax"] = round(ledger.total_tax_paid, 2)

        total_trades = len(trades)
        winning_trades = sum(1 for t in trades if t["net_pnl"] > 0)
        losing_trades = total_trades - winning_trades
        win_rate = (winning_trades / total_trades) if total_trades > 0 else 0.0

        gross_profit = gross_capital - initial_capital
        gross_return_pct = (gross_profit / initial_capital) * 100.0 if initial_capital > 0 else 0.0
        net_profit = net_capital - initial_capital
        net_return_pct = (net_profit / initial_capital) * 100.0 if initial_capital > 0 else 0.0

        total_fees = (
            ledger.total_commissions_paid
            + ledger.total_slippage_cost
            + ledger.total_fx_cost
            + ledger.total_fixed_fees
        )
        total_deductions = ledger.total_tax_paid + total_fees

        # Annualized Sharpe Ratio & Profit Factor
        sharpe = 0.0
        if len(step_net_returns) >= 2:
            arr_r = np.asarray(step_net_returns, dtype=np.float64)
            std_r = float(np.std(arr_r, ddof=1))
            if std_r > 1e-9:
                periods_per_year = max(1.0, 252.0 / max(1, horizon))
                sharpe = float((np.mean(arr_r) / std_r) * np.sqrt(periods_per_year))

        pos_net_sum = sum(t["net_pnl"] for t in trades if t["net_pnl"] > 0)
        neg_net_sum = abs(sum(t["net_pnl"] for t in trades if t["net_pnl"] < 0))
        profit_factor = (pos_net_sum / neg_net_sum) if neg_net_sum > 1e-6 else (9.99 if pos_net_sum > 0 else 0.0)

        per_ticker_list: List[Dict[str, Any]] = []
        for t_info in per_ticker_map.values():
            tc = t_info["trades_count"]
            wr = (t_info["winning_trades"] / tc) if tc > 0 else 0.0
            avg_ret_pct = (
                (t_info["net_pnl"] / max(t_info["allocated_sum"] / max(1, tc), 1.0)) * 100.0 if tc > 0 else 0.0
            )
            per_ticker_list.append(
                {
                    "stock_id": t_info["stock_id"],
                    "ticker": t_info["ticker"],
                    "name": t_info["name"],
                    "trades_count": tc,
                    "winning_trades": t_info["winning_trades"],
                    "losing_trades": t_info["losing_trades"],
                    "win_rate": round(wr, 4),
                    "win_rate_pct": f"{wr * 100.0:.1f}%",
                    "gross_pnl": round(t_info["gross_pnl"], 2),
                    "tax_paid": round(t_info["tax_paid"], 2),
                    "commissions_paid": round(t_info["commissions_paid"], 2),
                    "slippage_cost": round(t_info["slippage_cost"], 2),
                    "fx_cost": round(t_info["fx_cost"], 2),
                    "total_deductions": round(t_info["total_deductions"], 2),
                    "net_pnl": round(t_info["net_pnl"], 2),
                    "net_return_pct": round(avg_ret_pct, 2),
                }
            )
        per_ticker_list.sort(key=lambda x: x["net_pnl"], reverse=True)

        summary = {
            "model_key": model_key,
            "model_name": model_name,
            "model_type": model_type,
            "horizon": int(horizon),
            "initial_capital": round(initial_capital, 2),
            "gross_final_capital": round(gross_capital, 2),
            "net_final_capital": round(net_capital, 2),
            "gross_profit": round(gross_profit, 2),
            "gross_return_pct": round(gross_return_pct, 2),
            "net_profit": round(net_profit, 2),
            "net_return_pct": round(net_return_pct, 2),
            "total_tax_paid": round(ledger.total_tax_paid, 2),
            "total_commissions_paid": round(ledger.total_commissions_paid, 2),
            "total_slippage_cost": round(ledger.total_slippage_cost, 2),
            "total_fx_fees": round(ledger.total_fx_cost, 2),
            "total_fixed_fees": round(ledger.total_fixed_fees, 2),
            "total_broker_and_slippage_fees": round(total_fees, 2),
            "total_deductions": round(total_deductions, 2),
            "tax_drag_pct": round(gross_return_pct - net_return_pct, 2),
            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "losing_trades": losing_trades,
            "win_rate": round(win_rate, 4),
            "win_rate_pct": f"{win_rate * 100.0:.1f}%",
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "sharpe_ratio": round(sharpe, 3),
            "profit_factor": round(min(profit_factor, 99.99), 3),
        }

        return {
            "summary": summary,
            "equity_curve": equity_curve,
            "per_ticker_breakdown": per_ticker_list,
            "trades": trades,
        }

    @staticmethod
    def _expand_curve_to_all_dates(
        raw_curve: List[Dict[str, Any]],
        all_sim_dates: Sequence[pd.Timestamp],
        initial_capital: float,
    ) -> List[Dict[str, Any]]:
        """Ensure `equity_curve` has a point for every single day in `all_sim_dates`
        (linearly interpolating intermediate days when holding horizon > 1d).
        """
        if not all_sim_dates:
            return raw_curve
        by_date: Dict[str, Dict[str, Any]] = {}
        for pt in raw_curve:
            by_date[str(pt["date"])] = dict(pt)

        all_dt_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in all_sim_dates]
        known_indices: List[int] = [i for i, ds in enumerate(all_dt_strs) if ds in by_date]
        if not known_indices:
            return raw_curve

        expanded: List[Dict[str, Any]] = []
        peak_net = float(initial_capital)

        for idx, ds in enumerate(all_dt_strs):
            if ds in by_date:
                pt = dict(by_date[ds])
                net_v = float(pt.get("net_equity", initial_capital))
                if net_v > peak_net:
                    peak_net = net_v
                expanded.append(pt)
                continue

            # Find surrounding known points for smooth intermediate day progression
            prev_i = max([ki for ki in known_indices if ki < idx], default=known_indices[0])
            next_i = min([ki for ki in known_indices if ki > idx], default=known_indices[-1])
            p0 = by_date[all_dt_strs[prev_i]]
            p1 = by_date[all_dt_strs[next_i]]
            frac = ((idx - prev_i) / max(1, next_i - prev_i)) if next_i > prev_i else 1.0

            g_val = round(float(p0["gross_equity"]) + frac * (float(p1["gross_equity"]) - float(p0["gross_equity"])), 2)
            n_val = round(float(p0["net_equity"]) + frac * (float(p1["net_equity"]) - float(p0["net_equity"])), 2)
            if n_val > peak_net:
                peak_net = n_val
            dd = round(((peak_net - n_val) / peak_net) * 100.0, 2) if peak_net > 0 else 0.0

            expanded.append(
                {
                    "date": ds,
                    "gross_equity": g_val,
                    "net_equity": n_val,
                    "cumulative_tax": round(float(p0.get("cumulative_tax", 0.0)), 2),
                    "cumulative_fees": round(float(p0.get("cumulative_fees", 0.0)), 2),
                    "drawdown_pct": dd,
                }
            )
        return expanded

    @staticmethod
    def _build_partial_simulation_snapshot(
        details_by_method: Dict[str, Dict[str, Any]],
        target_keys: Sequence[str],
        cutoff_date_str: Optional[str],
        eff_h: int,
        simulation_mode: str,
        allocation_mode: str,
        eff_max_alloc: float,
        eff_rank_h: str,
        round_whole_shares: bool,
        filter_unprofitable_after_fees: bool,
        top_k: int,
        initial_capital: float,
        sim_first_dt: pd.Timestamp,
        current_dt_str: str,
        completed_days: int,
        total_days: int,
        rebalance_steps: int,
        stocks_evaluated: int,
        min_predicted_return_pct: float,
        min_predicted_category: int,
        stop_loss_pct: Optional[float],
        take_profit_pct: Optional[float],
        allow_short: bool,
        ded_cfg: DeductionConfig,
        eff_t: List[float],
    ) -> Dict[str, Any]:
        """Build a live partial simulation payload sliced up to `cutoff_date_str` so the UI chart,
        KPI cards, leaderboard, and trades table render and animate day-by-day as the simulation runs.
        """
        partial_curves: Dict[str, List[Dict[str, Any]]] = {}
        partial_trades: Dict[str, List[Dict[str, Any]]] = {}
        partial_tickers: Dict[str, List[Dict[str, Any]]] = {}
        partial_leaderboard: List[Dict[str, Any]] = []

        for m_key, m_res in details_by_method.items():
            full_curve = m_res["equity_curve"]
            full_trades = m_res["trades"]
            base_summary = dict(m_res["summary"])

            if cutoff_date_str is not None:
                c_slice = [pt for pt in full_curve if str(pt["date"]) <= cutoff_date_str]
                if not c_slice and full_curve:
                    c_slice = [full_curve[0]]
                t_slice = [tr for tr in full_trades if str(tr["entry_date"]) <= cutoff_date_str]
            else:
                c_slice = full_curve
                t_slice = full_trades

            partial_curves[m_key] = c_slice
            partial_trades[m_key] = t_slice[:250]
            partial_tickers[m_key] = m_res["per_ticker_breakdown"]

            if c_slice:
                last_pt = c_slice[-1]
                g_cap = float(last_pt.get("gross_equity", initial_capital))
                n_cap = float(last_pt.get("net_equity", initial_capital))
                g_prof = g_cap - initial_capital
                n_prof = n_cap - initial_capital
                g_ret = (g_prof / initial_capital) * 100.0 if initial_capital > 0 else 0.0
                n_ret = (n_prof / initial_capital) * 100.0 if initial_capital > 0 else 0.0
                c_tax = float(last_pt.get("cumulative_tax", 0.0))
                c_fees = float(last_pt.get("cumulative_fees", 0.0))
                max_dd = max((float(pt.get("drawdown_pct", 0.0)) for pt in c_slice), default=0.0)
                t_cnt = len(t_slice)
                w_cnt = sum(1 for tr in t_slice if float(tr.get("net_pnl", 0.0)) > 0)
                l_cnt = t_cnt - w_cnt
                wr = (w_cnt / t_cnt) if t_cnt > 0 else 0.0

                base_summary.update(
                    {
                        "gross_final_capital": round(g_cap, 2),
                        "net_final_capital": round(n_cap, 2),
                        "gross_profit": round(g_prof, 2),
                        "gross_return_pct": round(g_ret, 2),
                        "net_profit": round(n_prof, 2),
                        "net_return_pct": round(n_ret, 2),
                        "total_tax_paid": round(c_tax, 2),
                        "total_broker_and_slippage_fees": round(c_fees, 2),
                        "total_deductions": round(c_tax + c_fees, 2),
                        "tax_drag_pct": round(g_ret - n_ret, 2),
                        "total_trades": t_cnt,
                        "winning_trades": w_cnt,
                        "losing_trades": l_cnt,
                        "win_rate": round(wr, 4),
                        "win_rate_pct": f"{wr * 100.0:.1f}%",
                        "max_drawdown_pct": round(max_dd, 2),
                    }
                )
            partial_leaderboard.append(base_summary)

        partial_leaderboard.sort(
            key=lambda x: (
                x["net_final_capital"],
                x["net_return_pct"],
                x["sharpe_ratio"],
            ),
            reverse=True,
        )
        for rank_i, item in enumerate(partial_leaderboard, start=1):
            item["rank"] = rank_i

        best_method_summary = next(
            (item for item in partial_leaderboard if item["model_key"] != "buy_and_hold"),
            partial_leaderboard[0] if partial_leaderboard else {},
        )
        bh_summary = next(
            (item for item in partial_leaderboard if item["model_key"] == "buy_and_hold"),
            best_method_summary,
        )
        primary_key = (
            best_method_summary.get("model_key", "buy_and_hold")
            if len(target_keys) > 1
            else (target_keys[0] if target_keys[0] in details_by_method else best_method_summary.get("model_key", "buy_and_hold"))
        )

        return {
            "status": "running",
            "is_partial": True,
            "horizon": eff_h,
            "simulation_mode": simulation_mode,
            "allocation_mode": allocation_mode,
            "max_allocation_pct": eff_max_alloc,
            "ranking_horizon": eff_rank_h,
            "round_whole_shares": bool(round_whole_shares),
            "filter_unprofitable_after_fees": bool(filter_unprofitable_after_fees),
            "allow_short": bool(allow_short),
            "top_k": int(top_k),
            "initial_capital": round(float(initial_capital), 2),
            "sim_start_date": pd.Timestamp(sim_first_dt).strftime("%Y-%m-%d"),
            "sim_end_date": current_dt_str,
            "trading_sessions": completed_days,
            "total_trading_sessions": total_days,
            "rebalance_steps": rebalance_steps,
            "stocks_evaluated": stocks_evaluated,
            "entry_rules": {
                "min_predicted_return_pct": float(min_predicted_return_pct),
                "min_predicted_category": int(min_predicted_category),
                "max_allocation_pct": eff_max_alloc,
                "ranking_horizon": eff_rank_h,
                "round_whole_shares": bool(round_whole_shares),
                "filter_unprofitable_after_fees": bool(filter_unprofitable_after_fees),
                "allow_short": bool(allow_short),
                "stop_loss_pct": float(stop_loss_pct) if stop_loss_pct else None,
                "take_profit_pct": float(take_profit_pct) if take_profit_pct else None,
            },
            "deductions_config": ded_cfg.to_dict(),
            "thresholds": eff_t,
            "categories": {str(k): v for k, v in describe_all_categories(eff_t).items()},
            "primary_model_key": primary_key,
            "best_method": best_method_summary,
            "benchmark_summary": bh_summary,
            "leaderboard": partial_leaderboard,
            "equity_curves_by_method": partial_curves,
            "per_ticker_by_method": partial_tickers,
            "trades_by_method": partial_trades,
        }

    def run_simulation_from_dataframe(
        self,
        raw_df: pd.DataFrame,
        model_keys: Optional[Sequence[str]] = None,
        horizon: int = 2,
        initial_capital: float = 10000.0,
        deduction_cfg: Optional[DeductionConfig] = None,
        simulation_mode: str = "portfolio",
        allocation_mode: str = "weighted",
        max_allocation_pct: float = 25.0,
        ranking_horizon: str = "combined_1d_2d",
        round_whole_shares: bool = True,
        filter_unprofitable_after_fees: bool = True,
        top_k: int = 5,
        simulation_days: int = 90,
        sim_start_date: Optional[str] = None,
        sim_end_date: Optional[str] = None,
        min_predicted_return_pct: float = 0.0,
        min_predicted_category: int = 1,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        allow_short: bool = False,
        thresholds: Optional[Sequence[float]] = None,
        progress_callback: Optional[Callable[..., None]] = None,
        step_delay_sec: float = 0.0,
        xtb_only: bool = True,
    ) -> Dict[str, Any]:
        """Run single-method or all-29-methods trading & tax simulation on `raw_df`,
        generating a point on `equity_curve` for EVERY simulated day and streaming live day-by-day
        chart and table updates via `progress_callback`.
        """
        eff_h = int(max(1, horizon))
        eff_t = normalize_thresholds(thresholds or self.settings.thresholds)
        ded_cfg = deduction_cfg or DeductionConfig()
        eff_rank_h = str(ranking_horizon or "combined_1d_2d").lower().strip()
        if eff_rank_h not in ("combined_1d_2d", "2d", "1d"):
            eff_rank_h = "combined_1d_2d"
        eff_max_alloc = float(np.clip(float(max_allocation_pct if max_allocation_pct is not None else 25.0), 5.0, 100.0))

        if xtb_only:
            raw_df = filter_dataframe_to_xtb_universe(raw_df, exclude_close_only=True)  # type: ignore[assignment]
        scope_label = "XTB tradable stock(s)" if xtb_only else "database stock(s)"
        _invoke_progress_cb(
            progress_callback,
            6,
            f"Engineering features & targets (horizon={eff_h}d) across {raw_df['stock_id'].nunique() if not raw_df.empty else 0} {scope_label}...",
        )

        engineered_df, feature_cols = engineer_simulation_features(raw_df, horizon=eff_h, thresholds=eff_t)
        if engineered_df.empty:
            raise ValueError("Insufficient historical price data to engineer features for simulation.")

        unique_dates = sorted(pd.to_datetime(engineered_df["datetime"].unique()))
        if len(unique_dates) < 15:
            raise ValueError(f"Insufficient trading sessions ({len(unique_dates)}) for walk-forward simulation.")

        # Split unique trading sessions into Training Window (pre-simulation) and Simulation Window
        if sim_start_date:
            start_ts = pd.Timestamp(sim_start_date)
            end_ts = pd.Timestamp(sim_end_date) if sim_end_date else unique_dates[-1]
            sim_dates = [d for d in unique_dates if start_ts <= d <= end_ts]
            if not sim_dates:
                sim_dates = unique_dates[-min(len(unique_dates) // 2, max(10, int(simulation_days))) :]
        else:
            sim_len = min(max(10, int(simulation_days)), max(10, int(len(unique_dates) * 0.45)))
            sim_dates = unique_dates[-sim_len:]

        sim_first_dt = sim_dates[0]
        sim_last_dt = sim_dates[-1]
        train_df = engineered_df[engineered_df["datetime"] < sim_first_dt].reset_index(drop=True)
        if len(train_df) < 12:
            split_i = max(12, int(len(engineered_df) * 0.6))
            train_df = engineered_df.iloc[:split_i].reset_index(drop=True)
            sim_df = engineered_df.iloc[split_i:].reset_index(drop=True)
            sim_dates = sorted(pd.to_datetime(sim_df["datetime"].unique()))
            sim_first_dt = sim_dates[0]
            sim_last_dt = sim_dates[-1]
        else:
            sim_df = engineered_df[
                (engineered_df["datetime"] >= sim_first_dt) & (engineered_df["datetime"] <= sim_last_dt)
            ].reset_index(drop=True)

        # Step through simulation dates every `eff_h` sessions for trade entry/exit while keeping all `sim_dates` on the daily chart
        rebalance_dates = sim_dates[::eff_h]
        if not rebalance_dates:
            rebalance_dates = [sim_dates[0]]

        # Determine methods to simulate
        if model_keys is None or (len(model_keys) == 1 and str(model_keys[0]).lower() in ("all", "*", "compare")):
            target_keys = self.get_all_model_keys()
        else:
            target_keys = [str(k).lower().strip() for k in model_keys if str(k).lower().strip() != "buy_and_hold"]
            if not target_keys:
                target_keys = ["xgboost"]

        persisted_map = self.discover_persisted_models(horizon=eff_h)
        persisted_map_1d = self.discover_persisted_models(horizon=1) if eff_rank_h in ("combined_1d_2d", "1d") else {}
        stocks_evaluated_cnt = int(sim_df["stock_id"].nunique())

        # 1. Always simulate Buy & Hold Benchmark with the exact same tax & broker fee rules
        _invoke_progress_cb(
            progress_callback,
            10,
            f"Simulating Buy & Hold Benchmark across {len(sim_dates)} trading days...",
        )

        bh_df = sim_df.copy()
        bh_df["predicted_return"] = 0.01
        bh_df["ranking_score"] = 0.01
        bh_df["predicted_category"] = len(eff_t) + 1
        bh_result = self._simulate_single_method(
            model_key="buy_and_hold",
            sim_df_with_preds=bh_df,
            rebalance_dates=rebalance_dates,
            initial_capital=initial_capital,
            horizon=eff_h,
            deduction_cfg=ded_cfg,
            simulation_mode=simulation_mode,
            allocation_mode="equal",
            max_allocation_pct=100.0,
            ranking_horizon=eff_rank_h,
            round_whole_shares=False,
            filter_unprofitable_after_fees=False,
            top_k=top_k,
            min_predicted_return_pct=-100.0,
            min_predicted_category=1,
            stop_loss_pct=None,
            take_profit_pct=None,
            is_buy_and_hold=True,
            thresholds=eff_t,
        )
        bh_result["equity_curve"] = self._expand_curve_to_all_dates(
            bh_result["equity_curve"], sim_dates, initial_capital
        )
        for pt in bh_result["equity_curve"]:
            pt["benchmark_equity"] = pt["net_equity"]
        bh_curve_lookup = {pt["date"]: pt["net_equity"] for pt in bh_result["equity_curve"]}

        leaderboard: List[Dict[str, Any]] = []
        details_by_method: Dict[str, Dict[str, Any]] = {
            "buy_and_hold": bh_result,
        }

        # Weight model fitting progress by true model computational complexity so progress is linear with wall-clock time
        model_weights = [float(MODEL_COST_WEIGHTS.get(mk, 2.0)) for mk in target_keys]
        total_weight = max(1e-6, sum(model_weights))
        cum_weight = 0.0
        total_models = len(target_keys)
        model_phase_end_pct = 52 if total_models > 1 else 22

        for idx, m_key in enumerate(target_keys, start=1):
            w_cur = model_weights[idx - 1]
            pct_start = 12 + int((cum_weight / total_weight) * (model_phase_end_pct - 12))
            _invoke_progress_cb(
                progress_callback,
                pct_start,
                f"[Model {idx}/{total_models}] Fitting & predicting '{MODEL_DISPLAY_NAMES.get(m_key, m_key)}' across {len(sim_dates)} days...",
            )
            try:
                pred_rets, pred_cats = self._predict_for_simulation_frame(
                    model_key=m_key,
                    train_df=train_df,
                    sim_df=sim_df,
                    feature_cols=feature_cols,
                    horizon=eff_h,
                    thresholds=eff_t,
                    persisted_map=persisted_map,
                )
                m_sim_df = sim_df.copy()
                m_sim_df["predicted_return"] = pred_rets
                m_sim_df["predicted_category"] = pred_cats
                m_sim_df["ranking_score"] = pred_rets

                if eff_rank_h == "combined_1d_2d" and eff_h != 1 and "target_1d" in train_df.columns:
                    try:
                        # Use smaller recent slice for 1d auxiliary confirmation signal so multi-model runs don't stall
                        aux_train_df = train_df.tail(6000) if len(train_df) > 6000 else train_df
                        pred_1d_rets, _ = self._predict_for_simulation_frame(
                            model_key=m_key,
                            train_df=aux_train_df,
                            sim_df=sim_df,
                            feature_cols=feature_cols,
                            horizon=1,
                            thresholds=eff_t,
                            persisted_map=persisted_map_1d,
                        )
                        m_sim_df["predicted_return_1d"] = pred_1d_rets
                        m_sim_df["ranking_score"] = 0.40 * pred_1d_rets + 0.60 * pred_rets
                    except Exception:
                        pass

                m_res = self._simulate_single_method(
                    model_key=m_key,
                    sim_df_with_preds=m_sim_df,
                    rebalance_dates=rebalance_dates,
                    initial_capital=initial_capital,
                    horizon=eff_h,
                    deduction_cfg=ded_cfg,
                    simulation_mode=simulation_mode,
                    allocation_mode=allocation_mode,
                    max_allocation_pct=eff_max_alloc,
                    ranking_horizon=eff_rank_h,
                    round_whole_shares=round_whole_shares,
                    filter_unprofitable_after_fees=filter_unprofitable_after_fees,
                    top_k=top_k,
                    min_predicted_return_pct=min_predicted_return_pct,
                    min_predicted_category=min_predicted_category,
                    stop_loss_pct=stop_loss_pct,
                    take_profit_pct=take_profit_pct,
                    allow_short=allow_short,
                    is_buy_and_hold=False,
                    thresholds=eff_t,
                )
                m_res["equity_curve"] = self._expand_curve_to_all_dates(
                    m_res["equity_curve"], sim_dates, initial_capital
                )
                last_bh = initial_capital
                for pt in m_res["equity_curve"]:
                    if pt["date"] in bh_curve_lookup:
                        last_bh = bh_curve_lookup[pt["date"]]
                    pt["benchmark_equity"] = round(last_bh, 2)

                leaderboard.append(m_res["summary"])
                details_by_method[m_key] = m_res
            except Exception as exc:
                logger.warning("Skipping simulation for method '%s': %s", m_key, exc)

            cum_weight += w_cur

        # Add Buy & Hold Benchmark to leaderboard and sort by Net Final Capital DESC
        leaderboard.append(bh_result["summary"])

        # 2. Stream chronological day-by-day progression (Day 1 .. Day N) so the Frontend chart & tables draw live day by day!
        total_sim_days = len(sim_dates)
        if progress_callback is not None and total_sim_days > 0:
            for day_idx, sim_dt in enumerate(sim_dates, start=1):
                dt_str = pd.Timestamp(sim_dt).strftime("%Y-%m-%d")
                pct_day = min(
                    99,
                    model_phase_end_pct
                    + int((day_idx / max(1, total_sim_days)) * (99 - model_phase_end_pct)),
                )
                partial_snap = self._build_partial_simulation_snapshot(
                    details_by_method=details_by_method,
                    target_keys=target_keys,
                    cutoff_date_str=dt_str,
                    eff_h=eff_h,
                    simulation_mode=simulation_mode,
                    allocation_mode=allocation_mode,
                    eff_max_alloc=eff_max_alloc,
                    eff_rank_h=eff_rank_h,
                    round_whole_shares=round_whole_shares,
                    filter_unprofitable_after_fees=filter_unprofitable_after_fees,
                    top_k=top_k,
                    initial_capital=initial_capital,
                    sim_first_dt=sim_first_dt,
                    current_dt_str=dt_str,
                    completed_days=day_idx,
                    total_days=total_sim_days,
                    rebalance_steps=len(rebalance_dates),
                    stocks_evaluated=stocks_evaluated_cnt,
                    min_predicted_return_pct=min_predicted_return_pct,
                    min_predicted_category=min_predicted_category,
                    stop_loss_pct=stop_loss_pct,
                    take_profit_pct=take_profit_pct,
                    allow_short=allow_short,
                    ded_cfg=ded_cfg,
                    eff_t=eff_t,
                )
                top_m = partial_snap.get("best_method") or {}
                top_label = f"{top_m.get('model_name', '—')}: {top_m.get('net_final_capital', initial_capital):,.2f} ({top_m.get('net_return_pct', 0.0):+.2f}%)"
                _invoke_progress_cb(
                    progress_callback,
                    pct_day,
                    f"[Day {day_idx}/{total_sim_days}] Simulated {dt_str} — Leader: {top_label}",
                    partial_snap,
                )
                if step_delay_sec > 0.0 and day_idx < total_sim_days:
                    time.sleep(step_delay_sec)

        leaderboard.sort(
            key=lambda x: (
                x["net_final_capital"],
                x["net_return_pct"],
                x["sharpe_ratio"],
            ),
            reverse=True,
        )
        for rank_i, item in enumerate(leaderboard, start=1):
            item["rank"] = rank_i

        best_method_summary = next(
            (item for item in leaderboard if item["model_key"] != "buy_and_hold"),
            leaderboard[0],
        )
        primary_key = best_method_summary["model_key"] if len(target_keys) > 1 else target_keys[0]
        if primary_key not in details_by_method:
            primary_key = leaderboard[0]["model_key"]

        # Build compact curves & breakdowns map for all simulated methods so UI can switch methods instantaneously
        equity_curves_by_method = {k: v["equity_curve"] for k, v in details_by_method.items()}
        per_ticker_by_method = {k: v["per_ticker_breakdown"] for k, v in details_by_method.items()}
        trades_by_method = {k: v["trades"][:250] for k, v in details_by_method.items()}

        return {
            "horizon": eff_h,
            "simulation_mode": simulation_mode,
            "allocation_mode": allocation_mode,
            "max_allocation_pct": eff_max_alloc,
            "ranking_horizon": eff_rank_h,
            "round_whole_shares": bool(round_whole_shares),
            "filter_unprofitable_after_fees": bool(filter_unprofitable_after_fees),
            "allow_short": bool(allow_short),
            "top_k": int(top_k),
            "initial_capital": round(float(initial_capital), 2),
            "sim_start_date": pd.Timestamp(sim_first_dt).strftime("%Y-%m-%d"),
            "sim_end_date": pd.Timestamp(sim_last_dt).strftime("%Y-%m-%d"),
            "trading_sessions": len(sim_dates),
            "rebalance_steps": len(rebalance_dates),
            "stocks_evaluated": stocks_evaluated_cnt,
            "entry_rules": {
                "min_predicted_return_pct": float(min_predicted_return_pct),
                "min_predicted_category": int(min_predicted_category),
                "max_allocation_pct": eff_max_alloc,
                "ranking_horizon": eff_rank_h,
                "round_whole_shares": bool(round_whole_shares),
                "filter_unprofitable_after_fees": bool(filter_unprofitable_after_fees),
                "allow_short": bool(allow_short),
                "stop_loss_pct": float(stop_loss_pct) if stop_loss_pct else None,
                "take_profit_pct": float(take_profit_pct) if take_profit_pct else None,
            },
            "deductions_config": ded_cfg.to_dict(),
            "thresholds": eff_t,
            "categories": {str(k): v for k, v in describe_all_categories(eff_t).items()},
            "primary_model_key": primary_key,
            "best_method": best_method_summary,
            "benchmark_summary": bh_result["summary"],
            "leaderboard": leaderboard,
            "equity_curves_by_method": equity_curves_by_method,
            "per_ticker_by_method": per_ticker_by_method,
            "trades_by_method": trades_by_method,
        }

    def run_simulation_for_stocks(
        self,
        stock_ids: Optional[Sequence[int]] = None,
        max_stocks: Optional[int] = None,
        model_keys: Optional[Sequence[str]] = None,
        horizon: int = 2,
        initial_capital: float = 10000.0,
        deduction_cfg: Optional[DeductionConfig] = None,
        simulation_mode: str = "portfolio",
        allocation_mode: str = "weighted",
        max_allocation_pct: float = 25.0,
        ranking_horizon: str = "combined_1d_2d",
        round_whole_shares: bool = True,
        filter_unprofitable_after_fees: bool = True,
        top_k: int = 5,
        simulation_days: int = 90,
        sim_start_date: Optional[str] = None,
        sim_end_date: Optional[str] = None,
        min_predicted_return_pct: float = 0.0,
        min_predicted_category: int = 1,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        allow_short: bool = False,
        thresholds: Optional[Sequence[float]] = None,
        loader: Optional[SimulationDataLoader] = None,
        progress_callback: Optional[Callable[..., None]] = None,
        step_delay_sec: float = 0.0,
        xtb_only: bool = True,
    ) -> Dict[str, Any]:
        own_loader = loader is None
        data_loader = loader or SimulationDataLoader(settings=self.settings)
        try:
            scope_desc = "XTB tradable stocks" if xtb_only else "ALL database stocks"
            _invoke_progress_cb(
                progress_callback,
                3,
                f"Loading historical prices & indicators from PostgreSQL for {scope_desc if not stock_ids else f'stock_ids={stock_ids}'}...",
            )
            raw_df = data_loader.load_simulation_history(
                stock_ids=stock_ids,
                max_stocks=max_stocks,
                lookback_days=max(260, int(simulation_days) * 2 + 90),
                xtb_only=xtb_only,
            )
            if raw_df.empty:
                raise ValueError("No valid historical stock price data found in PostgreSQL for simulation.")

            return self.run_simulation_from_dataframe(
                raw_df=raw_df,
                model_keys=model_keys,
                horizon=horizon,
                initial_capital=initial_capital,
                deduction_cfg=deduction_cfg,
                simulation_mode=simulation_mode,
                allocation_mode=allocation_mode,
                max_allocation_pct=max_allocation_pct,
                ranking_horizon=ranking_horizon,
                round_whole_shares=round_whole_shares,
                filter_unprofitable_after_fees=filter_unprofitable_after_fees,
                top_k=top_k,
                simulation_days=simulation_days,
                sim_start_date=sim_start_date,
                sim_end_date=sim_end_date,
                min_predicted_return_pct=min_predicted_return_pct,
                min_predicted_category=min_predicted_category,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                allow_short=allow_short,
                thresholds=thresholds,
                progress_callback=progress_callback,
                step_delay_sec=step_delay_sec,
                xtb_only=xtb_only,
            )
        finally:
            if own_loader:
                data_loader.close()
