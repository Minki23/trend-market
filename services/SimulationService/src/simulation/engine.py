import json
from pathlib import Path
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
            X_tr = train_df[feature_cols]
            y_tr = train_df[target_col]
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
    ) -> Tuple[float, str]:
        """Check if stop-loss or take-profit was triggered within the holding horizon."""
        if entry_price <= 0:
            return raw_exit_price, f"Horizon {horizon}d"

        if stop_loss_pct is not None and stop_loss_pct > 0.0:
            sl_price = entry_price * (1.0 - (float(stop_loss_pct) / 100.0))
            if pd.notna(fwd_min_low) and float(fwd_min_low) <= sl_price:
                return float(sl_price), f"Stop-Loss (-{float(stop_loss_pct):.1f}%)"

        if take_profit_pct is not None and take_profit_pct > 0.0:
            tp_price = entry_price * (1.0 + (float(take_profit_pct) / 100.0))
            if pd.notna(fwd_max_high) and float(fwd_max_high) >= tp_price:
                return float(tp_price), f"Take-Profit (+{float(take_profit_pct):.1f}%)"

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
        allocation_mode: str = "equal",
        top_k: int = 5,
        min_predicted_return_pct: float = 0.0,
        min_predicted_category: int = 1,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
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

            if is_buy_and_hold:
                qualifying = day_slice.sort_values("stock_id", ascending=True)
                if simulation_mode == "portfolio":
                    qualifying = qualifying.head(max(1, int(top_k)))
            else:
                cond = (day_slice["predicted_return"] >= min_ret_decimal) & (
                    day_slice["predicted_category"] >= int(min_predicted_category)
                )
                qualifying = day_slice[cond].sort_values("predicted_return", ascending=False)
                if simulation_mode == "portfolio":
                    qualifying = qualifying.head(max(1, int(top_k)))

            step_start_net = net_capital
            step_start_gross = gross_capital

            if not qualifying.empty:
                n_pos = len(qualifying)
                if allocation_mode == "weighted" and not is_buy_and_hold and n_pos > 1:
                    pos_scores = np.maximum(qualifying["predicted_return"].to_numpy(dtype=np.float64), 1e-4)
                    weights = pos_scores / np.sum(pos_scores)
                else:
                    weights = np.full(n_pos, 1.0 / n_pos, dtype=np.float64)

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
                        )

                    breakdown = ledger.execute_round_trip(
                        allocated_capital=alloc_net,
                        entry_price=entry_p,
                        exit_price=resolved_exit_p,
                        direction=1,
                    )
                    raw_gross_pnl = alloc_gross * breakdown.gross_return_pct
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
                            "model_key": model_key,
                            "model_name": model_name,
                            "entry_date": pd.Timestamp(step_dt).strftime("%Y-%m-%d"),
                            "exit_date": exit_dt_str,
                            "entry_price": breakdown.entry_raw_price,
                            "exit_price": breakdown.exit_raw_price,
                            "effective_entry_price": breakdown.entry_effective_price,
                            "effective_exit_price": breakdown.exit_effective_price,
                            "allocated_capital": round(alloc_net, 2),
                            "shares": round(breakdown.shares, 4),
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

    def run_simulation_from_dataframe(
        self,
        raw_df: pd.DataFrame,
        model_keys: Optional[Sequence[str]] = None,
        horizon: int = 2,
        initial_capital: float = 10000.0,
        deduction_cfg: Optional[DeductionConfig] = None,
        simulation_mode: str = "portfolio",
        allocation_mode: str = "equal",
        top_k: int = 5,
        simulation_days: int = 90,
        sim_start_date: Optional[str] = None,
        sim_end_date: Optional[str] = None,
        min_predicted_return_pct: float = 0.0,
        min_predicted_category: int = 1,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        thresholds: Optional[Sequence[float]] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Run single-method or all-29-methods trading & tax simulation on `raw_df`."""
        eff_h = int(max(1, horizon))
        eff_t = normalize_thresholds(thresholds or self.settings.thresholds)
        ded_cfg = deduction_cfg or DeductionConfig()

        if progress_callback is not None:
            progress_callback(8, f"Engineering features & targets (horizon={eff_h}d) across {raw_df['stock_id'].nunique() if not raw_df.empty else 0} stock(s)...")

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

        # Step through simulation dates every `eff_h` sessions so trades do not overlap on the same capital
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

        # 1. Always simulate Buy & Hold Benchmark with the exact same tax & broker fee rules
        if progress_callback is not None:
            progress_callback(14, "Simulating Buy & Hold Benchmark with configured tax & broker fee rules...")

        bh_df = sim_df.copy()
        bh_df["predicted_return"] = 0.01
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
            top_k=top_k,
            min_predicted_return_pct=-100.0,
            min_predicted_category=1,
            stop_loss_pct=None,
            take_profit_pct=None,
            is_buy_and_hold=True,
            thresholds=eff_t,
        )
        bh_curve_lookup = {pt["date"]: pt["net_equity"] for pt in bh_result["equity_curve"]}

        leaderboard: List[Dict[str, Any]] = []
        details_by_method: Dict[str, Dict[str, Any]] = {
            "buy_and_hold": bh_result,
        }

        total_models = len(target_keys)
        for idx, m_key in enumerate(target_keys, start=1):
            pct = min(94, 16 + int((idx / max(1, total_models)) * 76))
            if progress_callback is not None:
                progress_callback(
                    pct,
                    f"[{idx}/{total_models}] Simulating '{MODEL_DISPLAY_NAMES.get(m_key, m_key)}' (Tax={ded_cfg.tax_rate_pct}%, Fee={ded_cfg.commission_pct}%)...",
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

                m_res = self._simulate_single_method(
                    model_key=m_key,
                    sim_df_with_preds=m_sim_df,
                    rebalance_dates=rebalance_dates,
                    initial_capital=initial_capital,
                    horizon=eff_h,
                    deduction_cfg=ded_cfg,
                    simulation_mode=simulation_mode,
                    allocation_mode=allocation_mode,
                    top_k=top_k,
                    min_predicted_return_pct=min_predicted_return_pct,
                    min_predicted_category=min_predicted_category,
                    stop_loss_pct=stop_loss_pct,
                    take_profit_pct=take_profit_pct,
                    is_buy_and_hold=False,
                    thresholds=eff_t,
                )
                # Attach benchmark_equity to each point on the method's equity curve
                last_bh = initial_capital
                for pt in m_res["equity_curve"]:
                    if pt["date"] in bh_curve_lookup:
                        last_bh = bh_curve_lookup[pt["date"]]
                    pt["benchmark_equity"] = round(last_bh, 2)

                leaderboard.append(m_res["summary"])
                details_by_method[m_key] = m_res
            except Exception as exc:
                logger.warning("Skipping simulation for method '%s': %s", m_key, exc)

        # Add Buy & Hold Benchmark to leaderboard and sort by Net Final Capital DESC
        for pt in bh_result["equity_curve"]:
            pt["benchmark_equity"] = pt["net_equity"]
        leaderboard.append(bh_result["summary"])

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
            "top_k": int(top_k),
            "initial_capital": round(float(initial_capital), 2),
            "sim_start_date": pd.Timestamp(sim_first_dt).strftime("%Y-%m-%d"),
            "sim_end_date": pd.Timestamp(sim_last_dt).strftime("%Y-%m-%d"),
            "trading_sessions": len(sim_dates),
            "rebalance_steps": len(rebalance_dates),
            "stocks_evaluated": int(sim_df["stock_id"].nunique()),
            "entry_rules": {
                "min_predicted_return_pct": float(min_predicted_return_pct),
                "min_predicted_category": int(min_predicted_category),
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
        allocation_mode: str = "equal",
        top_k: int = 5,
        simulation_days: int = 90,
        sim_start_date: Optional[str] = None,
        sim_end_date: Optional[str] = None,
        min_predicted_return_pct: float = 0.0,
        min_predicted_category: int = 1,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        thresholds: Optional[Sequence[float]] = None,
        loader: Optional[SimulationDataLoader] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        own_loader = loader is None
        data_loader = loader or SimulationDataLoader(settings=self.settings)
        try:
            if progress_callback is not None:
                progress_callback(
                    4,
                    f"Loading historical prices & indicators from PostgreSQL for {'ALL valid stocks' if not stock_ids else f'stock_ids={stock_ids}'}...",
                )
            raw_df = data_loader.load_simulation_history(
                stock_ids=stock_ids,
                max_stocks=max_stocks,
                lookback_days=max(420, int(simulation_days) * 3),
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
                top_k=top_k,
                simulation_days=simulation_days,
                sim_start_date=sim_start_date,
                sim_end_date=sim_end_date,
                min_predicted_return_pct=min_predicted_return_pct,
                min_predicted_category=min_predicted_category,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                thresholds=thresholds,
                progress_callback=progress_callback,
            )
        finally:
            if own_loader:
                data_loader.close()
