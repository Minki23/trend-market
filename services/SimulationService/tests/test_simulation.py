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


def test_simulation_filters_to_xtb_tradable_stocks() -> None:
    """Verify that MarketSimulator filters out non-XTB tickers and enriches XTB company names."""
    df = _make_synthetic_ohlcv(n_stocks=3, n_days=85)
    # Stock 1 = AAPL (on XTB), Stock 2 = SNOW (on XTB), Stock 3 = NON_XTB_FAKE_STOCK (not on XTB)
    ticker_map = {1: "AAPL", 2: "SNOW", 3: "NON_XTB_FAKE_STOCK"}
    df["ticker"] = df["stock_id"].map(ticker_map)
    df["name"] = "\\N"

    sim = MarketSimulator(settings=load_settings())
    res = sim.run_simulation_from_dataframe(
        raw_df=df,
        model_keys=["ridge"],
        horizon=2,
        initial_capital=10000.0,
        simulation_days=20,
        min_predicted_return_pct=-5.0,
        min_predicted_category=1,
    )

    assert res["stocks_evaluated"] == 2
    evaluated_tickers = {t["ticker"] for t in res["per_ticker_by_method"]["buy_and_hold"]}
    assert "NON_XTB_FAKE_STOCK" not in evaluated_tickers
    assert evaluated_tickers.issubset({"AAPL", "SNOW"})


def test_end_of_simulation_tax_whole_share_noop_and_fee_filter() -> None:
    """Verify end_of_simulation deferred tax settlement, FX & fixed fees, whole-share rounding when
    allocated capital cannot afford 1 share, and pre-trade fee profitability estimation.
    """
    cfg = DeductionConfig(
        preset="foreign_fx_broker",
        tax_rate_pct=19.0,
        tax_mode="end_of_simulation",
        commission_pct=0.20,
        min_commission=3.0,
        slippage_pct=0.05,
        fx_fee_pct=0.50,
        fixed_fee_per_trade=2.0,
    )
    ledger = TaxAndFeeLedger(cfg)

    # 1. Whole-share rounding when allocated capital (50 PLN) < 1 share price (200 PLN) -> 0 shares, 0 fees
    noop = ledger.execute_round_trip(allocated_capital=50.0, entry_price=200.0, exit_price=220.0, round_whole_shares=True)
    assert noop.shares == 0.0
    assert noop.allocated_capital == 0.0
    assert noop.total_commission == 0.0
    assert noop.net_pnl == 0.0

    # 2. Whole-share round trip with 1050 PLN at 100 PLN/share -> buys 10 whole shares, tax deferred until end_of_simulation
    t1 = ledger.execute_round_trip(allocated_capital=1050.0, entry_price=100.0, exit_price=115.0, round_whole_shares=True)
    assert t1.shares == 10.0
    assert t1.total_fx_cost > 0.0
    assert t1.fixed_fee_cost == 2.0
    assert t1.pre_tax_net_pnl > 0.0
    assert t1.tax_paid == 0.0  # Deferred until end_of_simulation

    settled_tax = ledger.settle_end_of_simulation_tax()
    assert settled_tax == pytest.approx(t1.pre_tax_net_pnl * 0.19, rel=1e-3)
    assert ledger.total_tax_paid == pytest.approx(settled_tax, rel=1e-3)

    # 3. Pre-trade fee profitability estimation: +0.05% expected return on 1000 PLN is unprofitable after 0.20% + 0.50% FX + 2.0 fixed fee
    shares_unprof, exp_net_unprof = ledger.estimate_expected_pre_tax_net_pnl(
        allocated_capital=1000.0,
        entry_price=100.0,
        expected_return=0.0005,
        round_whole_shares=True,
    )
    assert shares_unprof > 0
    assert exp_net_unprof < 0.0

    # +8.0% expected return is clearly profitable after fees
    shares_prof, exp_net_prof = ledger.estimate_expected_pre_tax_net_pnl(
        allocated_capital=1000.0,
        entry_price=100.0,
        expected_return=0.08,
        round_whole_shares=True,
    )
    assert shares_prof > 0
    assert exp_net_prof > 40.0


def test_stop_loss_take_profit_and_every_day_curve_expansion() -> None:
    """Verify _resolve_stop_take_exit triggers stop-loss and take-profit accurately,
    and _expand_curve_to_all_dates interpolates multi-day horizons so every day is on the chart.
    """
    # 1. Stop-Loss triggered (-3.0% on entry 100 -> 97.0 when forward low is 95.5)
    sl_p, sl_reason = MarketSimulator._resolve_stop_take_exit(
        entry_price=100.0,
        raw_exit_price=102.0,
        fwd_min_low=95.5,
        fwd_max_high=103.0,
        stop_loss_pct=3.0,
        take_profit_pct=5.0,
        horizon=3,
    )
    assert sl_p == pytest.approx(97.0)
    assert "Stop-Loss" in sl_reason

    # 2. Take-Profit triggered (+5.0% on entry 100 -> 105.0 when forward low is 99.0 and forward high is 106.5)
    tp_p, tp_reason = MarketSimulator._resolve_stop_take_exit(
        entry_price=100.0,
        raw_exit_price=102.0,
        fwd_min_low=99.0,
        fwd_max_high=106.5,
        stop_loss_pct=3.0,
        take_profit_pct=5.0,
        horizon=3,
    )
    assert tp_p == pytest.approx(105.0)
    assert "Take-Profit" in tp_reason

    # 3. Normal horizon exit when neither SL nor TP is hit
    h_p, h_reason = MarketSimulator._resolve_stop_take_exit(
        entry_price=100.0,
        raw_exit_price=101.8,
        fwd_min_low=98.5,
        fwd_max_high=102.5,
        stop_loss_pct=3.0,
        take_profit_pct=5.0,
        horizon=3,
    )
    assert h_p == pytest.approx(101.8)
    assert h_reason == "Horizon 3d"

    # 4. 5-day horizon simulation still produces an equity curve point for EVERY single day in the simulation window
    df = _make_synthetic_ohlcv(n_stocks=3, n_days=90)
    sim = MarketSimulator(settings=load_settings())
    res = sim.run_simulation_from_dataframe(
        raw_df=df,
        model_keys=["momentum_baseline"],
        horizon=5,
        initial_capital=10000.0,
        simulation_days=25,
        stop_loss_pct=2.5,
        take_profit_pct=4.5,
        min_predicted_return_pct=-5.0,
        min_predicted_category=1,
    )
    assert len(res["equity_curves_by_method"]["momentum_baseline"]) == res["trading_sessions"]
    assert len(res["equity_curves_by_method"]["buy_and_hold"]) == res["trading_sessions"]


def test_short_selling_execution_stop_loss_and_backtest() -> None:
    """Verify short selling (`allow_short=True`) profits when prices fall, applies short SL/TP
    correctly, estimates short fee profitability, and emits `side='SHORT'` trades in the ledger.
    """
    cfg = DeductionConfig(
        preset="gpw_standard",
        tax_rate_pct=19.0,
        tax_mode="loss_offset",
        commission_pct=0.19,
        min_commission=3.0,
        slippage_pct=0.05,
    )
    ledger = TaxAndFeeLedger(cfg)

    # 1. Short trade fee estimation: -8.0% expected price drop is profitable for a SHORT (direction=-1)
    sh_shares, sh_exp_net = ledger.estimate_expected_pre_tax_net_pnl(
        allocated_capital=2000.0,
        entry_price=100.0,
        expected_return=-0.08,
        round_whole_shares=True,
        direction=-1,
    )
    assert sh_shares >= 19.0
    assert sh_exp_net > 100.0

    # 2. Execute SHORT round-trip: entry at 100.0 -> exit at 90.0 (+11.11% gross short gain)
    short_bd = ledger.execute_round_trip(
        allocated_capital=2000.0,
        entry_price=100.0,
        exit_price=90.0,
        direction=-1,
        round_whole_shares=True,
    )
    assert short_bd.shares > 0
    assert short_bd.gross_pnl > 150.0
    assert short_bd.net_pnl > 100.0

    # 3. Short Stop-Loss (upward spike to 104.0 hits +3.0% short SL at 103.0) & Short Take-Profit (drop to 93.0 hits -5.0% short TP at 95.0)
    short_sl_p, short_sl_reason = MarketSimulator._resolve_stop_take_exit(
        entry_price=100.0,
        raw_exit_price=98.0,
        fwd_min_low=97.0,
        fwd_max_high=104.0,
        stop_loss_pct=3.0,
        take_profit_pct=5.0,
        horizon=2,
        direction=-1,
    )
    assert short_sl_p == pytest.approx(103.0)
    assert "Short Stop-Loss" in short_sl_reason

    short_tp_p, short_tp_reason = MarketSimulator._resolve_stop_take_exit(
        entry_price=100.0,
        raw_exit_price=98.0,
        fwd_min_low=93.0,
        fwd_max_high=101.0,
        stop_loss_pct=3.0,
        take_profit_pct=5.0,
        horizon=2,
        direction=-1,
    )
    assert short_tp_p == pytest.approx(95.0)
    assert "Short Take-Profit" in short_tp_reason

    # 4. Full simulation with allow_short=True executes both LONG and SHORT trades
    df = _make_synthetic_ohlcv(n_stocks=4, n_days=100)
    sim = MarketSimulator(settings=load_settings())
    res = sim.run_simulation_from_dataframe(
        raw_df=df,
        model_keys=["momentum_baseline", "mean_reversion_baseline"],
        horizon=2,
        initial_capital=10000.0,
        simulation_days=30,
        allow_short=True,
        min_predicted_return_pct=0.0,
        min_predicted_category=1,
        filter_unprofitable_after_fees=False,
    )
    assert res["allow_short"] is True
    all_trades = (
        res["trades_by_method"]["momentum_baseline"]
        + res["trades_by_method"]["mean_reversion_baseline"]
    )
    assert len(all_trades) > 0
    sides = {t["side"] for t in all_trades}
    assert "SHORT" in sides
    assert "LONG" in sides
