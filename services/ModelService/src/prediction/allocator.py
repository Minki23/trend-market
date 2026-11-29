import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


DEFAULT_BROKER_PRESETS: Dict[str, Dict[str, Any]] = {
    "gpw_standard": {
        "key": "gpw_standard",
        "label": "Poland GPW Standard (19% Belka Tax + 0.19% Broker Fee, min 3.00)",
        "tax_rate_pct": 19.0,
        "commission_pct": 0.19,
        "min_commission": 3.0,
        "slippage_pct": 0.05,
        "fx_fee_pct": 0.0,
        "fixed_fee_per_trade": 0.0,
    },
    "zero_commission": {
        "key": "zero_commission",
        "label": "Zero-Commission Broker (19% Belka Tax + 0% Fee + 0.10% Spread)",
        "tax_rate_pct": 19.0,
        "commission_pct": 0.0,
        "min_commission": 0.0,
        "slippage_pct": 0.10,
        "fx_fee_pct": 0.0,
        "fixed_fee_per_trade": 0.0,
    },
    "ike_ikze_tax_free": {
        "key": "ike_ikze_tax_free",
        "label": "IKE / IKZE Tax-Free Account (0% Tax + 0.19% Broker Fee, min 3.00)",
        "tax_rate_pct": 0.0,
        "commission_pct": 0.19,
        "min_commission": 3.0,
        "slippage_pct": 0.05,
        "fx_fee_pct": 0.0,
        "fixed_fee_per_trade": 0.0,
    },
    "foreign_fx_broker": {
        "key": "foreign_fx_broker",
        "label": "Foreign Market + FX Conversion (19% Tax + 0.15% Fee + 0.50% FX)",
        "tax_rate_pct": 19.0,
        "commission_pct": 0.15,
        "min_commission": 1.0,
        "slippage_pct": 0.05,
        "fx_fee_pct": 0.50,
        "fixed_fee_per_trade": 0.0,
    },
    "zero_friction": {
        "key": "zero_friction",
        "label": "Zero Friction Baseline (0% Tax + 0% Commission + 0% Slippage)",
        "tax_rate_pct": 0.0,
        "commission_pct": 0.0,
        "min_commission": 0.0,
        "slippage_pct": 0.0,
        "fx_fee_pct": 0.0,
        "fixed_fee_per_trade": 0.0,
    },
}


def compute_capped_diversified_weights(
    raw_scores: Sequence[float],
    volatilities: Sequence[float],
    allocation_mode: str = "weighted",
    max_allocation_pct: float = 25.0,
) -> np.ndarray:
    """Compute diversified portfolio weights across `N` selected candidates with a strict per-stock cap.

    - Supports `allocation_mode` in (`"weighted"`, `"equal"`, `"inverse_volatility"`).
    - No single stock can exceed `max_weight = clamp(max_allocation_pct / 100.0, 0.01, 1.0)`.
    - If `N * max_weight < 1.0` (e.g. only 2 stocks qualify and `max_allocation_pct == 25%`),
      each stock receives at most `max_weight` (25%) and the remaining 50% stays in unallocated cash.
    - When `N * max_weight >= 1.0` and some stock's initial weight exceeds `max_weight`, excess weight
      is iteratively redistributed to uncapped candidates up to `max_weight`.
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

    # Iteratively cap at max_w and redistribute excess among uncapped positions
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


def _compute_leg_commission(notional: float, commission_pct: float, min_commission: float) -> float:
    if notional <= 0.0:
        return 0.0
    rate = max(0.0, float(commission_pct)) / 100.0
    raw_comm = notional * rate
    if min_commission > 0.0 and (rate > 0.0 or min_commission > 0.0):
        eff_min = min(float(min_commission), notional * 0.10)
        return float(max(raw_comm, eff_min))
    return float(raw_comm)


def _extract_horizon_prediction(
    stock_entry: Dict[str, Any],
    horizon_key: str,
    selected_model: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    horizons_map = stock_entry.get("horizons") or {}
    h_data = horizons_map.get(horizon_key)
    if not isinstance(h_data, dict):
        return None

    preds_by_method: List[Dict[str, Any]] = h_data.get("predictions_by_method") or []
    consensus: Dict[str, Any] = h_data.get("consensus") or {}

    if selected_model and selected_model.lower().strip() not in ("all", "*", "compare", "consensus"):
        m_target = selected_model.lower().strip()
        for item in preds_by_method:
            if str(item.get("model_key", "")).lower().strip() == m_target:
                return {
                    "predicted_return": float(item.get("predicted_return", 0.0)),
                    "predicted_price": item.get("predicted_price"),
                    "predicted_category": int(item.get("predicted_category", 3)),
                    "category_label": str(item.get("category_label", "")),
                    "predicted_direction": str(item.get("predicted_direction", "UP")),
                    "model_used": str(item.get("model_name") or item.get("model_key")),
                    "agreement_ratio": 1.0,
                }

    if consensus:
        mean_ret = float(consensus.get("mean_predicted_return", 0.0))
        cat_val = int(consensus.get("category_from_mean_return", consensus.get("majority_vote_category", 3)))
        cat_label = str(
            consensus.get("category_from_mean_label") or consensus.get("majority_vote_category_label") or ""
        )
        best_pick = consensus.get("best_ranked_model_pick") or {}
        best_name = best_pick.get("model_name") or "Multi-Model Consensus"
        return {
            "predicted_return": mean_ret,
            "predicted_price": consensus.get("mean_predicted_price"),
            "predicted_category": cat_val,
            "category_label": cat_label,
            "predicted_direction": str(consensus.get("majority_direction", "UP" if mean_ret >= 0 else "DOWN")),
            "model_used": f"Consensus ({h_data.get('methods_count', len(preds_by_method))} models, top: {best_name})",
            "agreement_ratio": float(consensus.get("direction_agreement_ratio", 0.5)),
        }

    if preds_by_method:
        first = preds_by_method[0]
        return {
            "predicted_return": float(first.get("predicted_return", 0.0)),
            "predicted_price": first.get("predicted_price"),
            "predicted_category": int(first.get("predicted_category", 3)),
            "category_label": str(first.get("category_label", "")),
            "predicted_direction": str(first.get("predicted_direction", "UP")),
            "model_used": str(first.get("model_name") or first.get("model_key")),
            "agreement_ratio": 1.0,
        }

    return None


def build_diversified_investment_plan(
    stocks_payload: Sequence[Dict[str, Any]],
    budget: float = 10000.0,
    top_k: int = 5,
    max_allocation_pct: float = 25.0,
    allocation_mode: str = "weighted",
    ranking_horizon: str = "combined_1d_2d",
    selected_model: Optional[str] = None,
    min_predicted_return_pct: float = 0.5,
    min_predicted_category: int = 3,
    round_whole_shares: bool = True,
    filter_unprofitable_after_fees: bool = True,
    preset: str = "gpw_standard",
    commission_pct: Optional[float] = None,
    min_commission: Optional[float] = None,
    slippage_pct: Optional[float] = None,
    fx_fee_pct: Optional[float] = None,
    fixed_fee_per_trade: Optional[float] = None,
    tax_rate_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Rank predicted stocks and compute a diversified investment plan with exact monetary amounts,
    share counts, fee estimates, and unallocated cash reserves.
    """
    eff_budget = max(100.0, float(budget if budget is not None else 10000.0))
    eff_top_k = max(1, int(top_k if top_k is not None else 5))
    eff_max_alloc_pct = float(np.clip(float(max_allocation_pct if max_allocation_pct is not None else 25.0), 5.0, 100.0))
    eff_mode = str(allocation_mode or "weighted").lower().strip()
    if eff_mode not in ("weighted", "equal", "inverse_volatility"):
        eff_mode = "weighted"

    eff_rank_horizon = str(ranking_horizon or "combined_1d_2d").lower().strip()
    if eff_rank_horizon not in ("combined_1d_2d", "2d", "1d"):
        eff_rank_horizon = "combined_1d_2d"

    min_ret_dec = float(min_predicted_return_pct if min_predicted_return_pct is not None else 0.0) / 100.0
    min_cat = int(min_predicted_category if min_predicted_category is not None else 1)

    preset_key = str(preset or "gpw_standard").lower().strip()
    base_preset = DEFAULT_BROKER_PRESETS.get(preset_key, DEFAULT_BROKER_PRESETS["gpw_standard"])
    comm_pct = float(commission_pct if commission_pct is not None else base_preset["commission_pct"])
    min_comm = float(min_commission if min_commission is not None else base_preset["min_commission"])
    slip_pct = float(slippage_pct if slippage_pct is not None else base_preset["slippage_pct"])
    fx_pct = float(fx_fee_pct if fx_fee_pct is not None else base_preset["fx_fee_pct"])
    fixed_fee = float(fixed_fee_per_trade if fixed_fee_per_trade is not None else base_preset["fixed_fee_per_trade"])
    tax_pct = float(tax_rate_pct if tax_rate_pct is not None else base_preset["tax_rate_pct"])

    candidates: List[Dict[str, Any]] = []
    rejected_count = 0

    for s in stocks_payload:
        close_val = s.get("close")
        if close_val is None or float(close_val) <= 0.0:
            continue
        price_now = float(close_val)

        p1 = _extract_horizon_prediction(s, "1d", selected_model=selected_model)
        p2 = _extract_horizon_prediction(s, "2d", selected_model=selected_model)

        if p1 is None and p2 is None:
            continue

        ret_1d = float(p1["predicted_return"]) if p1 is not None else float(p2["predicted_return"]) * 0.5
        ret_2d = float(p2["predicted_return"]) if p2 is not None else float(p1["predicted_return"]) * 1.5
        price_1d = float(p1["predicted_price"]) if (p1 and p1.get("predicted_price") is not None) else round(price_now * (1.0 + ret_1d), 4)
        price_2d = float(p2["predicted_price"]) if (p2 and p2.get("predicted_price") is not None) else round(price_now * (1.0 + ret_2d), 4)
        cat_1d = int(p1["predicted_category"]) if p1 is not None else 3
        cat_2d = int(p2["predicted_category"]) if p2 is not None else cat_1d
        label_1d = str(p1["category_label"]) if p1 is not None else ""
        label_2d = str(p2["category_label"]) if p2 is not None else label_1d
        agree_1d = float(p1.get("agreement_ratio", 0.5)) if p1 is not None else 0.5
        agree_2d = float(p2.get("agreement_ratio", 0.5)) if p2 is not None else agree_1d
        model_used = str((p2 or p1 or {}).get("model_used", "Consensus"))

        if eff_rank_horizon == "1d":
            holding_return = ret_1d
            holding_cat = cat_1d
            holding_label = label_1d
            conviction_score = ret_1d
            holding_horizon_days = 1
            passes_filter = (ret_1d >= min_ret_dec) and (cat_1d >= min_cat)
        elif eff_rank_horizon == "2d":
            holding_return = ret_2d
            holding_cat = cat_2d
            holding_label = label_2d
            conviction_score = ret_2d
            holding_horizon_days = 2
            passes_filter = (ret_2d >= min_ret_dec) and (cat_2d >= min_cat)
        else:
            # combined_1d_2d: both 1d and 2d should confirm upward trajectory (or strong positive composite)
            conviction_score = 0.40 * ret_1d + 0.60 * ret_2d
            holding_return = ret_2d if p2 is not None else ret_1d
            holding_cat = max(cat_1d, cat_2d) if (ret_1d >= 0 and ret_2d >= 0) else min(cat_1d, cat_2d)
            holding_label = label_2d or label_1d
            holding_horizon_days = 2 if p2 is not None else 1
            passes_filter = (
                (holding_return >= min_ret_dec)
                and (conviction_score >= min_ret_dec * 0.8)
                and (ret_1d >= -0.002)
                and (holding_cat >= min_cat)
            )

        if not passes_filter or conviction_score <= 0.0:
            rejected_count += 1
            continue

        vol_20d = float(s.get("volatility_20d") or 0.02)
        if not np.isfinite(vol_20d) or vol_20d <= 0.0:
            vol_20d = 0.02

        candidates.append(
            {
                "stock_id": int(s["stock_id"]),
                "ticker": str(s.get("ticker", f"ID#{s['stock_id']}")),
                "name": str(s.get("name", s.get("ticker", ""))),
                "datetime": str(s.get("datetime", "")),
                "current_price": round(price_now, 4),
                "predicted_return_1d": round(ret_1d, 6),
                "predicted_return_1d_pct": f"{ret_1d:+.2%}",
                "predicted_price_1d": round(price_1d, 4),
                "predicted_category_1d": cat_1d,
                "category_label_1d": label_1d,
                "predicted_return_2d": round(ret_2d, 6),
                "predicted_return_2d_pct": f"{ret_2d:+.2%}",
                "predicted_price_2d": round(price_2d, 4),
                "predicted_category_2d": cat_2d,
                "category_label_2d": label_2d,
                "conviction_score": round(conviction_score, 6),
                "conviction_score_pct": f"{conviction_score:+.2%}",
                "holding_horizon_days": holding_horizon_days,
                "holding_expected_return": holding_return,
                "holding_category": holding_cat,
                "holding_category_label": holding_label,
                "volatility_20d": round(vol_20d, 6),
                "volatility_20d_pct": f"{vol_20d * 100.0:.2f}%",
                "agreement_ratio": round(0.5 * (agree_1d + agree_2d), 4),
                "model_used": model_used,
            }
        )

    # Sort all qualifying candidates by conviction_score DESC
    candidates.sort(key=lambda x: (x["conviction_score"], x["holding_expected_return"]), reverse=True)

    # Select top candidates (checking fee profitability if enabled)
    # First take up to top_k * 2 candidates so if one fails whole-share / fee-coverage check, next candidate can fill in
    shortlist = candidates[: max(eff_top_k * 2, eff_top_k)]

    selected: List[Dict[str, Any]] = shortlist[:eff_top_k]
    if not selected:
        return {
            "budget": round(eff_budget, 2),
            "total_allocated_capital": 0.0,
            "total_share_value": 0.0,
            "total_estimated_fees": 0.0,
            "unallocated_cash": round(eff_budget, 2),
            "allocation_utilization_pct": 0.0,
            "expected_portfolio_gross_profit": 0.0,
            "expected_portfolio_net_profit": 0.0,
            "expected_portfolio_net_return_pct": 0.0,
            "positions_count": 0,
            "top_k": eff_top_k,
            "max_allocation_pct": eff_max_alloc_pct,
            "allocation_mode": eff_mode,
            "ranking_horizon": eff_rank_horizon,
            "round_whole_shares": bool(round_whole_shares),
            "filter_unprofitable_after_fees": bool(filter_unprofitable_after_fees),
            "qualifying_candidates_count": len(candidates),
            "rejected_candidates_count": rejected_count,
            "diversification_note": "No stocks met the minimum predicted return and category thresholds today. 100% of budget kept safely in cash.",
            "allocations": [],
        }

    # Iteratively prune any candidate that cannot buy >= 1 share or fails fee coverage
    active_pool = list(shortlist)
    final_allocations: List[Dict[str, Any]] = []

    for _attempt in range(len(active_pool) + 1):
        current_picks = active_pool[:eff_top_k]
        if not current_picks:
            final_allocations = []
            break

        weights = compute_capped_diversified_weights(
            raw_scores=[c["conviction_score"] for c in current_picks],
            volatilities=[c["volatility_20d"] for c in current_picks],
            allocation_mode=eff_mode,
            max_allocation_pct=eff_max_alloc_pct,
        )

        failed_stock_id: Optional[int] = None
        trial_allocations: List[Dict[str, Any]] = []

        for idx, cand in enumerate(current_picks):
            w = float(weights[idx])
            target_budget_slice = eff_budget * w
            price_in = cand["current_price"]
            exp_ret = cand["holding_expected_return"]
            slip_rate = slip_pct / 100.0
            fx_rate = fx_pct / 100.0
            tax_rate = tax_pct / 100.0

            eff_entry_p = price_in * (1.0 + slip_rate)
            est_entry_comm = _compute_leg_commission(target_budget_slice, comm_pct, min_comm)
            est_entry_fx = target_budget_slice * fx_rate
            half_fixed = fixed_fee / 2.0
            avail_for_shares = max(0.0, target_budget_slice - est_entry_comm - est_entry_fx - half_fixed)

            if round_whole_shares:
                shares = float(math.floor(avail_for_shares / eff_entry_p)) if eff_entry_p > 0 else 0.0
            else:
                shares = round(avail_for_shares / eff_entry_p, 4) if eff_entry_p > 0 else 0.0

            if shares <= 0.0:
                failed_stock_id = cand["stock_id"]
                break

            share_cost = shares * price_in
            eff_entry_notional = shares * eff_entry_p
            entry_comm = _compute_leg_commission(eff_entry_notional, comm_pct, min_comm)
            entry_fx = eff_entry_notional * fx_rate
            entry_slip = share_cost * slip_rate
            total_invested_with_entry_fee = share_cost + entry_comm + entry_fx + half_fixed

            expected_exit_price = price_in * (1.0 + exp_ret)
            eff_exit_p = expected_exit_price * (1.0 - slip_rate)
            exit_notional = shares * eff_exit_p
            exit_comm = _compute_leg_commission(exit_notional, comm_pct, min_comm)
            exit_fx = exit_notional * fx_rate
            exit_slip = (shares * expected_exit_price) * slip_rate

            total_fees = entry_comm + exit_comm + entry_fx + exit_fx + entry_slip + exit_slip + fixed_fee
            gross_profit = shares * (expected_exit_price - price_in)
            pre_tax_net_profit = gross_profit - total_fees
            est_tax = max(0.0, pre_tax_net_profit * tax_rate)
            expected_net_profit = pre_tax_net_profit - est_tax
            expected_net_return_pct = (
                (expected_net_profit / total_invested_with_entry_fee) * 100.0
                if total_invested_with_entry_fee > 0
                else 0.0
            )

            if filter_unprofitable_after_fees and expected_net_profit <= 0.0:
                failed_stock_id = cand["stock_id"]
                break

            rationale = (
                f"1d: {cand['predicted_return_1d_pct']} ({cand['predicted_price_1d']:.2f}) | "
                f"2d: {cand['predicted_return_2d_pct']} ({cand['predicted_price_2d']:.2f}) | "
                f"Vol20d: {cand['volatility_20d_pct']}"
            )

            trial_allocations.append(
                {
                    "rank": len(trial_allocations) + 1,
                    **cand,
                    "target_weight": round(w, 4),
                    "target_weight_pct": round(w * 100.0, 2),
                    "target_budget_amount": round(target_budget_slice, 2),
                    "shares": int(shares) if round_whole_shares else round(shares, 4),
                    "share_value": round(share_cost, 2),
                    "allocated_amount": round(total_invested_with_entry_fee, 2),
                    "actual_weight_pct": round((total_invested_with_entry_fee / eff_budget) * 100.0, 2),
                    "estimated_entry_fee": round(entry_comm + entry_fx + half_fixed, 2),
                    "estimated_total_fees": round(total_fees, 2),
                    "estimated_tax": round(est_tax, 2),
                    "expected_gross_profit": round(gross_profit, 2),
                    "expected_net_profit": round(expected_net_profit, 2),
                    "expected_net_return_pct": round(expected_net_return_pct, 2),
                    "rationale": rationale,
                }
            )

        if failed_stock_id is not None:
            active_pool = [c for c in active_pool if c["stock_id"] != failed_stock_id]
            continue

        final_allocations = trial_allocations
        break

    total_allocated = round(sum(a["allocated_amount"] for a in final_allocations), 2)
    total_share_val = round(sum(a["share_value"] for a in final_allocations), 2)
    total_fees_sum = round(sum(a["estimated_total_fees"] for a in final_allocations), 2)
    unallocated_cash = round(max(0.0, eff_budget - total_allocated), 2)
    utilization_pct = round((total_allocated / eff_budget) * 100.0, 2) if eff_budget > 0 else 0.0
    exp_gross_sum = round(sum(a["expected_gross_profit"] for a in final_allocations), 2)
    exp_net_sum = round(sum(a["expected_net_profit"] for a in final_allocations), 2)
    exp_port_net_ret_pct = round((exp_net_sum / eff_budget) * 100.0, 2) if eff_budget > 0 else 0.0

    if not final_allocations:
        div_note = "No qualifying stocks remained after whole-share and broker fee profitability checks. 100% of budget kept in cash."
    elif len(final_allocations) < eff_top_k and utilization_pct < 95.0:
        div_note = (
            f"Diversified across {len(final_allocations)} stock(s) with {eff_max_alloc_pct:.0f}% per-stock cap. "
            f"{unallocated_cash:.2f} ({100.0 - utilization_pct:.1f}%) kept in cash reserve to prevent over-concentration."
        )
    else:
        div_note = (
            f"Diversified across {len(final_allocations)} stock(s) (mode={eff_mode}, max {eff_max_alloc_pct:.0f}% per stock). "
            f"Invested {total_allocated:.2f} ({utilization_pct:.1f}%), cash reserve {unallocated_cash:.2f}."
        )

    return {
        "budget": round(eff_budget, 2),
        "total_allocated_capital": total_allocated,
        "total_share_value": total_share_val,
        "total_estimated_fees": total_fees_sum,
        "unallocated_cash": unallocated_cash,
        "allocation_utilization_pct": utilization_pct,
        "expected_portfolio_gross_profit": exp_gross_sum,
        "expected_portfolio_net_profit": exp_net_sum,
        "expected_portfolio_net_return_pct": exp_port_net_ret_pct,
        "positions_count": len(final_allocations),
        "top_k": eff_top_k,
        "max_allocation_pct": eff_max_alloc_pct,
        "allocation_mode": eff_mode,
        "ranking_horizon": eff_rank_horizon,
        "round_whole_shares": bool(round_whole_shares),
        "filter_unprofitable_after_fees": bool(filter_unprofitable_after_fees),
        "qualifying_candidates_count": len(candidates),
        "rejected_candidates_count": rejected_count,
        "diversification_note": div_note,
        "allocations": final_allocations,
    }
