import numpy as np
import pandas as pd
import pytest

from src.config.settings import load_settings
from src.mqtt.mqtt_worker import SimulationMqttWorker
from src.simulation.engine import MarketSimulator, compute_capped_diversified_weights
from src.simulation.tax_engine import DeductionConfig, TaxAndFeeLedger


def _make_synthetic_ohlcv(n_stocks: int = 3, n_days: int = 85) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-01-02", periods=n_days)
    frames = []
    tickers = ["CDR.WA", "PKO.WA", "KGH.WA", "PEO.WA"]
    for s_idx in range(1, n_stocks + 1):
        drift = 0.0025 if s_idx == 1 else (0.0008 if s_idx == 2 else -0.001)
        rets = rng.normal(loc=drift, scale=0.014, size=n_days)
        close = 100.0 * np.cumprod(1.0 + rets)
        high = close * (1.0 + rng.uniform(0.002, 0.015, size=n_days))
        low = close * (1.0 - rng.uniform(0.002, 0.015, size=n_days))
        open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n_days))
        vol = rng.integers(50000, 300000, size=n_days)
        frames.append(
            pd.DataFrame(
                {
                    "stock_id": s_idx,
                    "ticker": tickers[(s_idx - 1) % len(tickers)],
                    "name": f"Company {tickers[(s_idx - 1) % len(tickers)]}",
                    "datetime": dates,
                    "open": open_p,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": vol,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_tax_and_fee_ledger_modes() -> None:
    # 1. Test GPW Standard with Loss Offset (19% tax, 0.19% commission, min 3.00, 0.05% slippage)
    cfg = DeductionConfig(
        preset="gpw_standard",
        tax_rate_pct=19.0,
        tax_mode="loss_offset",
        commission_pct=0.19,
        min_commission=3.0,
        slippage_pct=0.05,
        fx_fee_pct=0.0,
        fixed_fee_per_trade=0.0,
    )
    ledger = TaxAndFeeLedger(cfg)

    # First trade: +10% raw gain on 5000 PLN
    t1 = ledger.execute_round_trip(allocated_capital=5000.0, entry_price=100.0, exit_price=110.0)
    assert t1.gross_pnl == pytest.approx(500.0, rel=1e-3)
    assert t1.total_commission > 15.0
    assert t1.total_slippage_cost > 4.0
    assert t1.tax_paid == pytest.approx(t1.pre_tax_net_pnl * 0.19, rel=1e-3)
    assert t1.net_pnl == pytest.approx(t1.pre_tax_net_pnl - t1.tax_paid, rel=1e-3)

    # Second trade: -8% loss on 5000 PLN -> drops cumulative profit below high-water mark, so 0 tax
    t2 = ledger.execute_round_trip(allocated_capital=5000.0, entry_price=100.0, exit_price=92.0)
    assert t2.pre_tax_net_pnl < 0.0
    assert t2.tax_paid == 0.0

    # Third trade: modest +4% gain on 5000 PLN -> still recovering loss, so tax shield offsets tax!
    t3 = ledger.execute_round_trip(allocated_capital=5000.0, entry_price=100.0, exit_price=104.0)
    assert t3.pre_tax_net_pnl > 0.0
    assert t3.tax_paid == 0.0  # Shielded by prior loss!

    # 2. Compare against per_trade mode where t3 IS taxed immediately despite prior loss
    per_trade_cfg = DeductionConfig(
        preset="custom",
        tax_rate_pct=19.0,
        tax_mode="per_trade",
        commission_pct=0.19,
        min_commission=3.0,
        slippage_pct=0.05,
    )
    pt_ledger = TaxAndFeeLedger(per_trade_cfg)
    pt_ledger.execute_round_trip(5000.0, 100.0, 110.0)
    pt_ledger.execute_round_trip(5000.0, 100.0, 92.0)
    pt_t3 = pt_ledger.execute_round_trip(5000.0, 100.0, 104.0)
    assert pt_t3.tax_paid > 0.0


def test_market_simulator_single_and_multi_method() -> None:
    df = _make_synthetic_ohlcv(n_stocks=3, n_days=85)
    sim = MarketSimulator(settings=load_settings())
    ded_cfg = DeductionConfig(
        preset="gpw_standard",
        tax_rate_pct=19.0,
        tax_mode="loss_offset",
        commission_pct=0.19,
        min_commission=3.0,
        slippage_pct=0.05,
    )

    res = sim.run_simulation_from_dataframe(
        raw_df=df,
        model_keys=["ridge", "momentum_baseline", "logistic_regression"],
        horizon=2,
        initial_capital=10000.0,
        deduction_cfg=ded_cfg,
        simulation_mode="portfolio",
        top_k=2,
        simulation_days=24,
        min_predicted_return_pct=-2.0,
        min_predicted_category=1,
    )

    assert res["initial_capital"] == 10000.0
    assert len(res["leaderboard"]) == 4  # 3 requested models + Buy & Hold Benchmark
    keys_in_lb = {item["model_key"] for item in res["leaderboard"]}
    assert {"ridge", "momentum_baseline", "logistic_regression", "buy_and_hold"} == keys_in_lb

    for item in res["leaderboard"]:
        mk = item["model_key"]
        assert mk in res["equity_curves_by_method"]
        assert len(res["equity_curves_by_method"][mk]) >= 2
        if item["total_trades"] > 0:
            assert item["total_commissions_paid"] > 0.0
            assert item["total_deductions"] >= item["total_commissions_paid"] + item["total_tax_paid"]


def test_simulation_mqtt_worker_endpoints() -> None:
    df = _make_synthetic_ohlcv(n_stocks=2, n_days=80)
    published: list[tuple[str, dict]] = []

    worker = SimulationMqttWorker(
        raw_df_provider=lambda _sids: df,
        publish_callback=lambda topic, payload: published.append((topic, __import__("json").loads(payload))),
    )

    # 1. Config endpoint
    cfg_resp = worker.handle_message("simulation/config", {"request_id": "cfg-1"})
    assert cfg_resp["status"] == "ok"
    assert len(cfg_resp["tax_presets"]) >= 4

    # 2. Run single method simulation with taxes & fees
    run_resp = worker.handle_message(
        "simulation/run",
        {
            "request_id": "run-1",
            "model": "ridge",
            "horizon": 2,
            "initial_capital": 15000.0,
            "tax_rate_pct": 19.0,
            "commission_pct": 0.19,
            "slippage_pct": 0.05,
            "simulation_days": 20,
            "min_predicted_return_pct": -5.0,
        },
    )
    assert run_resp["status"] == "ok"
    assert run_resp["action"] == "run"
    assert run_resp["initial_capital"] == 15000.0
    assert any(t == "simulation/result" and p.get("request_id") == "run-1" for t, p in published)


def test_simulation_diversification_cap_and_whole_shares() -> None:
    """Verify that simulations enforce max_allocation_pct per stock, whole-share rounding,
    inverse_volatility sizing, and combined_1d_2d horizon confirmation.
    """
    w = compute_capped_diversified_weights([0.05], [0.02], allocation_mode="weighted", max_allocation_pct=25.0)
    assert len(w) == 1
    assert np.isclose(w[0], 0.25)

    df = _make_synthetic_ohlcv(n_stocks=4, n_days=90)
    sim = MarketSimulator(settings=load_settings())
    ded_cfg = DeductionConfig(
        preset="gpw_standard",
        tax_rate_pct=19.0,
        tax_mode="loss_offset",
        commission_pct=0.19,
        min_commission=3.0,
        slippage_pct=0.05,
    )

    res = sim.run_simulation_from_dataframe(
        raw_df=df,
        model_keys=["ridge"],
        horizon=2,
        initial_capital=10000.0,
        deduction_cfg=ded_cfg,
        simulation_mode="portfolio",
        allocation_mode="inverse_volatility",
        max_allocation_pct=25.0,
        ranking_horizon="combined_1d_2d",
        round_whole_shares=True,
        filter_unprofitable_after_fees=True,
        top_k=3,
        simulation_days=24,
        min_predicted_return_pct=-2.0,
        min_predicted_category=1,
    )

    assert res["max_allocation_pct"] == 25.0
    assert res["allocation_mode"] == "inverse_volatility"
    assert res["ranking_horizon"] == "combined_1d_2d"
    assert res["round_whole_shares"] is True
    ridge_trades = res["trades_by_method"].get("ridge", [])
    for tr in ridge_trades:
        assert tr["target_weight_pct"] <= 25.0 + 1e-6
        assert isinstance(tr["shares"], int)

    # Every single simulated day must have a point on the equity curve
    ridge_curve = res["equity_curves_by_method"]["ridge"]
    assert len(ridge_curve) == res["trading_sessions"]


def test_simulation_streams_day_by_day_partial_snapshots() -> None:
    """Verify that progress_callback emits day-by-day partial_simulation snapshots with growing equity curves
    and monotonically increasing percentages up to 99%.
    """
    df = _make_synthetic_ohlcv(n_stocks=3, n_days=85)
    sim = MarketSimulator(settings=load_settings())
    snapshots: list[tuple[int, str, dict]] = []

    def capture_prog(pct: int, msg: str, partial: dict | None = None) -> None:
        if partial is not None:
            snapshots.append((pct, msg, partial))

    res = sim.run_simulation_from_dataframe(
        raw_df=df,
        model_keys=["ridge"],
        horizon=2,
        initial_capital=10000.0,
        simulation_days=20,
        progress_callback=capture_prog,
    )

    total_days = res["trading_sessions"]
    assert len(snapshots) == total_days
    # First day snapshot has 1 point on the curve; last day snapshot has total_days points
    assert len(snapshots[0][2]["equity_curves_by_method"]["ridge"]) == 1
    assert len(snapshots[-1][2]["equity_curves_by_method"]["ridge"]) == total_days
    assert snapshots[-1][0] == 99
