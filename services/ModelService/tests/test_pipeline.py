import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from src.config.settings import load_settings
from src.data.loader import compute_indicators_from_ohlcv
from src.data.validation import DataValidationError, DataValidator, sort_stock_data
from src.dataset.builder import DatasetBuilder, generate_target, get_feature_columns
from src.dataset.splitter import ChronologicalSplitter
from src.features.classification import (
    assign_categories,
    describe_all_categories,
    format_category_label,
    normalize_thresholds,
)
from src.features.lag_features import add_lag_features
from src.features.returns import add_return_features
from src.features.technical import (
    add_all_technical_features,
    add_bollinger_features,
    add_ema_features,
)
from src.features.volatility import add_volatility_features
from src.models.registry import MODEL_DISPLAY_NAMES, build_model_pipeline
from src.mqtt.mqtt_worker import ModelMqttWorker
from src.prediction.allocator import build_diversified_investment_plan, compute_capped_diversified_weights
from src.prediction.predictor import MultiModelComparator, StockPredictor
from src.training.evaluation import compute_metrics
from src.training.trainer import ModelTrainer


def _make_synthetic_stock_df(n_days: int = 80, stocks: tuple[int, ...] = (101, 202)) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="B")
    frames = []
    for sid in stocks:
        base_price = 100.0 if sid == 101 else 50.0
        rets = rng.normal(0.001, 0.025, size=n_days)
        close = base_price * np.cumprod(1.0 + rets)
        open_p = close * (1.0 + rng.normal(0, 0.003, size=n_days))
        high_p = np.maximum(open_p, close) * 1.01
        low_p = np.minimum(open_p, close) * 0.99
        vol = rng.integers(10_000, 100_000, size=n_days)

        sma_20 = pd.Series(close).rolling(20, min_periods=1).mean().values
        ema_12 = pd.Series(close).ewm(span=12, adjust=False).mean().values
        ema_26 = pd.Series(close).ewm(span=26, adjust=False).mean().values
        macd = ema_12 - ema_26
        macd_sig = pd.Series(macd).ewm(span=9, adjust=False).mean().values
        macd_hist = macd - macd_sig
        boll_low = sma_20 * 0.95
        boll_up = sma_20 * 1.05
        boll_w = (boll_up - boll_low) / sma_20

        frames.append(
            pd.DataFrame(
                {
                    "indicator_id": np.arange(len(dates)) + sid * 1000,
                    "stock_id": sid,
                    "datetime": dates,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close,
                    "volume": vol,
                    "atr": close * 0.02,
                    "bollinger_lower": boll_low,
                    "bollinger_upper": boll_up,
                    "bollinger_width": boll_w,
                    "date_continuity": True,
                    "ema_12": ema_12,
                    "ema_26": ema_26,
                    "macd": macd,
                    "macd_signal": macd_sig,
                    "macd_hist": macd_hist,
                    "obv": np.cumsum(vol * np.sign(rets)).astype(np.int64),
                    "rsi": np.clip(50.0 + rng.normal(0, 10, size=n_days), 5.0, 95.0),
                    "sma_20": sma_20,
                    "two_crows": False,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_return_calculation_per_stock() -> None:
    df = pd.DataFrame(
        {
            "stock_id": [1, 1, 1, 2, 2, 2],
            "datetime": pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-01", "2025-01-02", "2025-01-03"]
            ),
            "close": [100.0, 110.0, 121.0, 50.0, 45.0, 54.0],
        }
    )
    out = add_return_features(df, windows=(1, 2))
    assert np.isnan(out.loc[0, "return_1d"])
    assert np.isclose(out.loc[1, "return_1d"], 0.10)
    assert np.isclose(out.loc[2, "return_2d"], 0.21)
    assert np.isnan(out.loc[3, "return_1d"])
    assert np.isclose(out.loc[4, "return_1d"], -0.10)
    assert np.isclose(out.loc[5, "return_2d"], 0.08)


def test_volatility_calculation_per_stock() -> None:
    df = _make_synthetic_stock_df(n_days=30, stocks=(1, 2))
    df = add_return_features(df, windows=(1,))
    out = add_volatility_features(df, windows=(5, 10))
    assert "volatility_5d" in out.columns
    assert "volatility_10d" in out.columns

    s1 = out[out["stock_id"] == 1].reset_index(drop=True)
    assert s1["volatility_5d"].iloc[:5].isna().all()
    expected_std = s1["return_1d"].iloc[1:6].std(ddof=1)
    assert np.isclose(s1["volatility_5d"].iloc[5], expected_std)


def test_bollinger_position_and_zero_division_guard() -> None:
    df = pd.DataFrame(
        {
            "stock_id": [1, 1],
            "datetime": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "close": [105.0, 100.0],
            "bollinger_lower": [100.0, 100.0],
            "bollinger_upper": [110.0, 100.0],
        }
    )
    out = add_bollinger_features(df)
    assert np.isclose(out.loc[0, "bollinger_position"], 0.5)
    assert np.isfinite(out.loc[1, "bollinger_position"])
    assert np.isclose(out.loc[1, "bollinger_position"], 0.5)


def test_ema_distance_and_difference() -> None:
    df = pd.DataFrame(
        {
            "stock_id": [1],
            "datetime": pd.to_datetime(["2025-01-01"]),
            "close": [100.0],
            "ema_12": [104.0],
            "ema_26": [98.0],
        }
    )
    out = add_ema_features(df)
    assert np.isclose(out.loc[0, "ema_12_distance"], 0.04)
    assert np.isclose(out.loc[0, "ema_26_distance"], -0.02)
    assert np.isclose(out.loc[0, "ema_difference"], 0.06)


def test_lag_generation_per_stock_and_leakage_rejection() -> None:
    df = _make_synthetic_stock_df(n_days=25, stocks=(1, 2))
    out = add_lag_features(df, lags=(1, 2, 5), columns=("rsi", "macd"))
    for k in (1, 2, 5):
        assert f"rsi_lag_{k}" in out.columns
        assert f"macd_lag_{k}" in out.columns

    s2 = out[out["stock_id"] == 2].reset_index(drop=True)
    assert np.isnan(s2.loc[0, "rsi_lag_1"])
    assert np.isclose(s2.loc[1, "rsi_lag_1"], s2.loc[0, "rsi"])

    with pytest.raises(ValueError, match="strictly positive"):
        add_lag_features(df, lags=(-1,), columns=("rsi",))


def test_category_binning_and_custom_thresholds() -> None:
    """Verify 5-category binning (1: <=-5%, 2: -5% to -2%, 3: -2% to 2%, 4: 2% to 5%, 5: >5%)
    and easy reconfiguration to custom thresholds or percentage inputs.
    """
    default_t = [-0.05, -0.02, 0.02, 0.05]
    returns = [-0.10, -0.05, -0.03, -0.02, 0.0, 0.02, 0.035, 0.05, 0.08]
    cats = assign_categories(returns, thresholds=default_t)
    assert list(cats) == [1, 1, 2, 2, 3, 3, 4, 4, 5]

    # Percentage syntax [-5, -2, 2, 5] must normalize identically to [-0.05, -0.02, 0.02, 0.05]
    assert normalize_thresholds([-5, -2, 2, 5]) == [-0.05, -0.02, 0.02, 0.05]
    cats_pct = assign_categories(returns, thresholds=[-5, -2, 2, 5])
    assert list(cats_pct) == [1, 1, 2, 2, 3, 3, 4, 4, 5]

    # Custom 3-category thresholds [-3%, +3%] -> categories 1..3
    cats_3 = assign_categories([-0.04, 0.0, 0.04], thresholds=[-0.03, 0.03])
    assert list(cats_3) == [1, 2, 3]
    desc = describe_all_categories([-0.03, 0.03])
    assert len(desc) == 3
    assert "-3.0%" in format_category_label(1, [-0.03, 0.03])


def test_two_day_and_multi_horizon_targets() -> None:
    prices = [100.0, 101.0, 94.0, 95.0, 99.0, 105.0, 110.0, 112.0, 115.0, 120.0]
    df = pd.DataFrame(
        {
            "stock_id": [1] * len(prices),
            "datetime": pd.date_range("2025-01-01", periods=len(prices), freq="B"),
            "close": prices,
        }
    )
    out2 = generate_target(df, horizon=2, thresholds=[-0.05, -0.02, 0.02, 0.05])
    assert "target_2d" in out2.columns
    assert "target_cat_2d" in out2.columns
    # Row 0: close[2] / close[0] - 1 = 94 / 100 - 1 = -0.06 -> Category 1 (<= -5%)
    assert np.isclose(out2.loc[0, "target_2d"], -0.06)
    assert int(out2.loc[0, "target_cat_2d"]) == 1
    # Row 1: close[3] / close[1] - 1 = 95 / 101 - 1 = -0.0594 -> Category 1
    assert int(out2.loc[1, "target_cat_2d"]) == 1
    # Row 2: close[4] / close[2] - 1 = 99 / 94 - 1 = +0.05319 -> Category 5 (> +5%)
    assert int(out2.loc[2, "target_cat_2d"]) == 5
    assert out2["target_2d"].iloc[-2:].isna().all()


def test_data_validation_duplicates_and_sorting() -> None:
    df = pd.DataFrame(
        {
            "stock_id": [2, 1, 1, 1, -5],
            "datetime": ["2025-01-02", "2025-01-03", "2025-01-01", "2025-01-01", "2025-01-01"],
            "open": [50.0, 100.0, 99.0, 100.0, 10.0],
            "high": [52.0, 102.0, 101.0, 102.0, 11.0],
            "low": [49.0, 98.0, 98.0, 99.0, 9.0],
            "close": [51.0, 101.0, 100.0, 100.5, 10.0],
            "volume": [1000, 2000, 1500, 1600, 500],
            "rsi": [55.0, 60.0, 45.0, 46.0, 50.0],
            "atr": [1.0, 1.2, 1.1, 1.1, 0.5],
        }
    )
    validator = DataValidator(min_history_rows=1)
    clean_df, report = validator.validate(df, return_report=True)

    assert report.invalid_stock_id_count == 1
    assert report.duplicate_count == 1
    assert not clean_df.duplicated(subset=["stock_id", "datetime"]).any()
    assert list(clean_df["stock_id"]) == [1, 1, 2]
    assert clean_df.loc[0, "datetime"] < clean_df.loc[1, "datetime"]


def test_chronological_split_no_overlap() -> None:
    df = _make_synthetic_stock_df(n_days=90, stocks=(101, 202))
    splitter = ChronologicalSplitter()
    train_df, val_df, test_df = splitter.split_by_dates(df)

    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    assert train_df["datetime"].max() < val_df["datetime"].min()
    assert val_df["datetime"].max() < test_df["datetime"].min()


def test_no_data_leakage_from_future_rows() -> None:
    """Critical test (Point 24 & 53): mutating future rows t+1..t+N must NEVER change any feature at row t."""
    df_orig = _make_synthetic_stock_df(n_days=70, stocks=(101,))
    df_modified = df_orig.copy()

    cutoff_idx = 45
    df_modified.loc[cutoff_idx + 1 :, "close"] *= 10.0
    df_modified.loc[cutoff_idx + 1 :, "high"] *= 10.0
    df_modified.loc[cutoff_idx + 1 :, "low"] *= 10.0
    df_modified.loc[cutoff_idx + 1 :, "open"] *= 10.0
    df_modified.loc[cutoff_idx + 1 :, "volume"] *= 50
    df_modified.loc[cutoff_idx + 1 :, "rsi"] = 99.0
    df_modified.loc[cutoff_idx + 1 :, "macd"] = 999.0

    builder = DatasetBuilder()
    proc_orig = builder.process_dataframe(df_orig, drop_incomplete=False, require_target=True, validate_input=False)
    proc_mod = builder.process_dataframe(
        df_modified, drop_incomplete=False, require_target=True, validate_input=False
    )

    feature_cols = get_feature_columns(proc_orig)
    pd.testing.assert_frame_equal(
        proc_orig.loc[:cutoff_idx, feature_cols],
        proc_mod.loc[:cutoff_idx, feature_cols],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_compute_indicators_from_ohlcv_fallback() -> None:
    """Verify that stocks with only OHLCV price rows (and missing/NULL technical_indicators rows)
    have all technical indicators computed on the fly without error.
    """
    raw_df = _make_synthetic_stock_df(n_days=50, stocks=(101,))
    ohlcv_only = raw_df[["stock_id", "datetime", "open", "high", "low", "close", "volume"]].copy()
    ohlcv_only["rsi"] = np.nan
    ohlcv_only["macd"] = np.nan
    ohlcv_only["sma_20"] = np.nan

    enriched = compute_indicators_from_ohlcv(ohlcv_only)
    for col in ("sma_20", "ema_12", "ema_26", "macd", "macd_signal", "macd_hist", "rsi", "atr", "obv"):
        assert col in enriched.columns
        assert enriched[col].notna().all()


def test_all_prediction_methods_registry() -> None:
    """Verify that every regression, heuristic, ensemble, and native classification model in the registry
    builds, fits, and predicts without error.
    """
    raw_df = _make_synthetic_stock_df(n_days=60, stocks=(101, 202))
    builder = DatasetBuilder()
    proc_df = builder.process_dataframe(raw_df, horizon=2, lookback=10)
    feat_cols = get_feature_columns(proc_df)
    X, y = DatasetBuilder.extract_xy(proc_df, target_col="target_2d", feature_cols=feat_cols)

    for model_key in MODEL_DISPLAY_NAMES:
        pipe = build_model_pipeline(model_key=model_key, thresholds=[-0.05, -0.02, 0.02, 0.05], horizon=2)
        pipe.fit(X, y)
        preds = pipe.predict(X.iloc[:5])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


def test_end_to_end_2d_training_classification_comparison_and_mqtt(tmp_path: Path) -> None:
    """Verify end-to-end 1d and 2d training, persistence of multiple regression & classification methods,
    single-model prediction, all-methods comparison, and MQTT message handling on model/predict,
    model/compare, and model/config.
    """
    raw_df = _make_synthetic_stock_df(n_days=120, stocks=(101, 202))
    settings = load_settings()
    settings.models_dir = tmp_path / "models"
    settings.models = ["dummy", "momentum_baseline", "ridge", "xgboost"]
    settings.classification_models = ["dummy_classifier", "logistic_regression", "xgboost_clf"]

    builder = DatasetBuilder(settings=settings)
    proc_df = builder.process_dataframe(raw_df, horizons=[1, 2], lookback=10)
    feature_cols = get_feature_columns(proc_df)

    trainer = ModelTrainer(settings=settings)
    for h in (1, 2):
        best, all_res, final_eval = trainer.run_model_comparison_and_selection(
            df=proc_df,
            model_keys=settings.models,
            classification_model_keys=settings.classification_models,
            include_classification_models=True,
            target_col=f"target_{h}d",
            horizon=h,
            feature_cols=feature_cols,
            tune_hyperparameters=False,
            save_all_models=True,
            output_dir=settings.models_dir,
        )
        assert best["model_key"] in (settings.models + settings.classification_models)
        assert "category_accuracy" in best["mean_metrics"]

    # 1. Single-model prediction (2d horizon)
    predictor_2d = StockPredictor(model_key="xgboost", horizon=2, settings=settings)
    preds_2d = predictor_2d.predict_from_dataframe(raw_df)
    assert len(preds_2d) == 2
    assert set(preds_2d["stock_id"]) == {101, 202}
    assert (preds_2d["horizon"] == 2).all()
    assert preds_2d["predicted_category"].isin([1, 2, 3, 4, 5]).all()

    # 2. Native classifier prediction (with category probabilities 1..5)
    clf_predictor = StockPredictor(model_key="logistic_regression", horizon=2, settings=settings)
    clf_preds = clf_predictor.predict_from_dataframe(raw_df)
    assert len(clf_preds) == 2
    assert clf_preds["predicted_category"].isin([1, 2, 3, 4, 5]).all()
    assert clf_preds["category_probabilities"].iloc[0] is not None
    assert "category_3" in clf_preds["category_probabilities"].iloc[0]

    # 3. MQTT worker handling: model/predict (single method), model/compare (all methods), and model/config
    published_messages: List[Tuple[str, dict]] = []

    def capture_publish(topic: str, payload_str: str) -> None:
        published_messages.append((topic, json.loads(payload_str)))

    worker = ModelMqttWorker(
        settings=settings,
        models_dir=settings.models_dir,
        raw_df_provider=lambda sids: raw_df[raw_df["stock_id"].isin(sids)] if sids else raw_df,
        publish_callback=capture_publish,
    )

    # 3a. Send message to choose specific method ("xgboost") for 1d and 2d
    resp_single = worker.handle_message(
        "model/predict",
        {"request_id": "test-single", "stock_id": 101, "model": "xgboost", "horizons": [1, 2]},
    )
    assert resp_single["status"] == "ok"
    assert resp_single["action"] == "predict"
    assert resp_single["selected_model"] == "xgboost"
    assert len(resp_single["stocks"]) == 1
    assert "1d" in resp_single["stocks"][0]["horizons"]
    assert "2d" in resp_single["stocks"][0]["horizons"]
    preds_101_2d = resp_single["stocks"][0]["horizons"]["2d"]["predictions_by_method"]
    assert len(preds_101_2d) == 1
    assert preds_101_2d[0]["model_key"] == "xgboost"
    assert 1 <= preds_101_2d[0]["predicted_category"] <= 5

    # 3b. Send message to use ALL methods and get comparison
    resp_cmp = worker.handle_message(
        "model/compare",
        {"request_id": "test-cmp", "stock_id": 101, "horizons": [1, 2]},
    )
    assert resp_cmp["status"] == "ok"
    assert resp_cmp["action"] == "compare"
    h2_info = resp_cmp["stocks"][0]["horizons"]["2d"]
    assert h2_info["methods_count"] == len(settings.models) + len(settings.classification_models)
    assert "majority_vote_category" in h2_info["consensus"]
    assert "best_ranked_model_pick" in h2_info["consensus"]
    assert len(resp_cmp["leaderboard"]["2d"]) == len(settings.models) + len(settings.classification_models)

    # 3c. Send message to dynamically change category thresholds (e.g. [-4%, -1%, +1%, +4%])
    resp_cfg = worker.handle_message(
        "model/config",
        {"request_id": "test-cfg", "thresholds": [-0.04, -0.01, 0.01, 0.04]},
    )
    assert resp_cfg["status"] == "ok"
    assert resp_cfg["classification"]["thresholds"] == [-0.04, -0.01, 0.01, 0.04]
    result_msgs = [(t, m) for t, m in published_messages if t == "model/result"]
    progress_msgs = [(t, m) for t, m in published_messages if t == "model/progress"]
    assert len(result_msgs) == 3
    assert len(progress_msgs) >= 3
    assert "investment_plan" in resp_cmp


def test_diversified_investment_allocator_caps_and_fee_filter() -> None:
    """Verify diversification per-stock cap (not everything into one stock), cash reserve retention,
    whole-share rounding, and broker fee profitability filtering.
    """
    # 1. If only 2 stocks qualify and max_allocation_pct is 25%, each gets at most 25% and 50% stays in cash
    w_two = compute_capped_diversified_weights([0.04, 0.02], [0.02, 0.02], allocation_mode="weighted", max_allocation_pct=25.0)
    assert len(w_two) == 2
    assert np.all(w_two <= 0.25 + 1e-9)
    assert np.isclose(np.sum(w_two), 0.50)

    # 2. If 5 stocks qualify and max_allocation_pct is 25%, weights sum to 1.0 and none exceeds 0.25
    w_five = compute_capped_diversified_weights(
        [0.10, 0.03, 0.02, 0.015, 0.01],
        [0.015, 0.02, 0.02, 0.025, 0.03],
        allocation_mode="inverse_volatility",
        max_allocation_pct=25.0,
    )
    assert len(w_five) == 5
    assert np.all(w_five <= 0.25 + 1e-9)
    assert np.isclose(np.sum(w_five), 1.0)

    sample_stocks = [
        {
            "stock_id": 1,
            "ticker": "CDR.WA",
            "name": "CD Projekt",
            "close": 100.0,
            "datetime": "2026-11-28",
            "volatility_20d": 0.018,
            "horizons": {
                "1d": {"consensus": {"mean_predicted_return": 0.018, "mean_predicted_price": 101.8, "category_from_mean_return": 3}},
                "2d": {"consensus": {"mean_predicted_return": 0.035, "mean_predicted_price": 103.5, "category_from_mean_return": 4}},
            },
        },
        {
            "stock_id": 2,
            "ticker": "PKO.WA",
            "name": "PKO BP",
            "close": 50.0,
            "datetime": "2026-11-28",
            "volatility_20d": 0.014,
            "horizons": {
                "1d": {"consensus": {"mean_predicted_return": 0.012, "mean_predicted_price": 50.6, "category_from_mean_return": 3}},
                "2d": {"consensus": {"mean_predicted_return": 0.028, "mean_predicted_price": 51.4, "category_from_mean_return": 4}},
            },
        },
        {
            "stock_id": 3,
            "ticker": "TINY.WA",
            "name": "Tiny Gain Below Broker Fee",
            "close": 40.0,
            "datetime": "2026-11-28",
            "volatility_20d": 0.020,
            "horizons": {
                "1d": {"consensus": {"mean_predicted_return": 0.0005, "mean_predicted_price": 40.02, "category_from_mean_return": 3}},
                "2d": {"consensus": {"mean_predicted_return": 0.001, "mean_predicted_price": 40.04, "category_from_mean_return": 3}},
            },
        },
    ]

    plan = build_diversified_investment_plan(
        stocks_payload=sample_stocks,
        budget=10000.0,
        top_k=5,
        max_allocation_pct=25.0,
        allocation_mode="weighted",
        ranking_horizon="combined_1d_2d",
        min_predicted_return_pct=0.05,
        min_predicted_category=3,
        round_whole_shares=True,
        filter_unprofitable_after_fees=True,
        preset="gpw_standard",
    )

    # TINY.WA should be filtered out because +0.1% gain cannot cover 0.19% + min 3.00 PLN fees & slippage
    assert plan["positions_count"] == 2
    tickers_picked = [a["ticker"] for a in plan["allocations"]]
    assert tickers_picked == ["CDR.WA", "PKO.WA"]
    for alloc in plan["allocations"]:
        assert alloc["actual_weight_pct"] <= 25.0 + 1e-6
        assert isinstance(alloc["shares"], int)
        assert alloc["expected_net_profit"] > 0.0
    assert plan["unallocated_cash"] >= 5000.0


def test_xtb_tradable_universe_filtering_and_enrichment() -> None:
    """Verify that XTB cash stocks mapping filters out non-XTB stocks and closeOnly=True instruments,
    and enriches missing company names from xtb_cash_stocks.json.
    """
    from src.data.xtb_universe import (
        enrich_company_name_from_xtb,
        filter_dataframe_to_xtb_universe,
        load_xtb_tradable_universe,
    )

    universe = load_xtb_tradable_universe(exclude_close_only=True)
    assert len(universe) > 5000
    assert "AAPL" in universe
    assert "MAIR" in universe
    assert "11B.WA" in universe
    # 01C.PL has closeOnly=True in xtb_cash_stocks.json so it must be excluded when exclude_close_only=True
    assert "01C.WA" not in universe

    assert enrich_company_name_from_xtb("MAIR", "\\N") == "Madison Air Solutions Corp - class A"
    assert enrich_company_name_from_xtb("AAPL", "AAPL") == "Apple Inc"

    raw_df = _make_synthetic_stock_df(n_days=60, stocks=(101, 202))
    raw_df["ticker"] = np.where(raw_df["stock_id"] == 101, "AAPL", "NOT_ON_XTB_TICKER")
    raw_df["name"] = "\\N"

    filtered = filter_dataframe_to_xtb_universe(raw_df)
    assert set(filtered["ticker"].unique()) == {"AAPL"}
    assert set(filtered["name"].unique()) == {"Apple Inc"}


def test_allocator_modes_redistribution_and_horizon_signals() -> None:
    """Test equal, weighted, and inverse_volatility modes, weight redistribution when one stock hits max_allocation_pct,
    1d vs 2d vs combined_1d_2d horizon ranking, fractional vs whole shares, and empty candidate edge cases.
    """
    # 1. Weight redistribution: 4 stocks with scores [10.0, 1.0, 1.0, 1.0] and max_allocation_pct=35%
    # Uncapped weights would be [0.769, 0.077, 0.077, 0.077]; capped at 35% redistributes remaining 65% across the other 3 (~21.67% each)
    w_redist = compute_capped_diversified_weights(
        [10.0, 1.0, 1.0, 1.0],
        [0.02, 0.02, 0.02, 0.02],
        allocation_mode="weighted",
        max_allocation_pct=35.0,
    )
    assert np.isclose(w_redist[0], 0.35)
    assert np.allclose(w_redist[1:], (1.0 - 0.35) / 3.0, atol=1e-5)
    assert np.isclose(np.sum(w_redist), 1.0)

    # 2. Equal mode with 2 stocks and 20% cap -> each gets 20% (total 40%, 60% cash reserve)
    w_eq = compute_capped_diversified_weights([0.05, 0.02], [0.01, 0.05], allocation_mode="equal", max_allocation_pct=20.0)
    assert np.allclose(w_eq, [0.20, 0.20])

    # 3. Inverse volatility mode: identical scores [0.03, 0.03] but stock 0 has half the volatility of stock 1 -> stock 0 gets 2x weight
    w_iv = compute_capped_diversified_weights(
        [0.03, 0.03],
        [0.01, 0.02],
        allocation_mode="inverse_volatility",
        max_allocation_pct=80.0,
    )
    assert np.isclose(w_iv[0], 2.0 * w_iv[1], rtol=1e-4)
    assert np.isclose(np.sum(w_iv), 1.0)

    # 4. Empty candidate list
    w_empty = compute_capped_diversified_weights([], [], allocation_mode="weighted", max_allocation_pct=25.0)
    assert len(w_empty) == 0

    stocks = [
        {
            "stock_id": 10,
            "ticker": "AAPL",
            "name": "Apple Inc",
            "close": 200.0,
            "datetime": "2026-11-28",
            "volatility_20d": 0.012,
            "horizons": {
                "1d": {
                    "consensus": {"mean_predicted_return": 0.025, "mean_predicted_price": 205.0, "category_from_mean_return": 4},
                    "predictions_by_method": [
                        {"model_key": "xgboost", "model_name": "XGBoost", "predicted_return": 0.030, "predicted_price": 206.0, "predicted_category": 4, "category_label": "4"}
                    ],
                },
                "2d": {
                    "consensus": {"mean_predicted_return": 0.040, "mean_predicted_price": 208.0, "category_from_mean_return": 4},
                    "predictions_by_method": [
                        {"model_key": "xgboost", "model_name": "XGBoost", "predicted_return": 0.045, "predicted_price": 209.0, "predicted_category": 4, "category_label": "4"}
                    ],
                },
            },
        },
        {
            "stock_id": 20,
            "ticker": "BAD1D",
            "name": "Bad 1D Dropper",
            "close": 100.0,
            "datetime": "2026-11-28",
            "volatility_20d": 0.025,
            "horizons": {
                "1d": {"consensus": {"mean_predicted_return": -0.025, "mean_predicted_price": 97.5, "category_from_mean_return": 2}},
                "2d": {"consensus": {"mean_predicted_return": 0.022, "mean_predicted_price": 102.2, "category_from_mean_return": 4}},
            },
        },
    ]

    # In combined_1d_2d mode, BAD1D is rejected because its 1d return is -2.5% (< -0.2%)
    plan_combined = build_diversified_investment_plan(
        stocks_payload=stocks,
        budget=10000.0,
        top_k=5,
        max_allocation_pct=30.0,
        allocation_mode="inverse_volatility",
        ranking_horizon="combined_1d_2d",
        selected_model="xgboost",
        min_predicted_return_pct=1.0,
        min_predicted_category=3,
        round_whole_shares=False,
        preset="ike_ikze_tax_free",
    )
    assert plan_combined["positions_count"] == 1
    assert plan_combined["allocations"][0]["ticker"] == "AAPL"
    assert plan_combined["allocations"][0]["estimated_tax"] == 0.0  # IKE/IKZE is 0% tax
    assert plan_combined["allocations"][0]["predicted_return_2d"] == 0.045  # Used selected_model='xgboost'

    # In 2d-only mode, BAD1D qualifies because 2d return is +2.2% (Cat 4)
    plan_2d = build_diversified_investment_plan(
        stocks_payload=stocks,
        budget=10000.0,
        top_k=5,
        max_allocation_pct=30.0,
        allocation_mode="equal",
        ranking_horizon="2d",
        min_predicted_return_pct=1.0,
        min_predicted_category=3,
        round_whole_shares=True,
        preset="zero_friction",
    )
    assert plan_2d["positions_count"] == 2
    assert plan_2d["total_estimated_fees"] == 0.0

    # When threshold is impossibly high (50%), 0 stocks qualify and 100% stays in unallocated_cash
    plan_none = build_diversified_investment_plan(
        stocks_payload=stocks,
        budget=15000.0,
        min_predicted_return_pct=50.0,
    )
    assert plan_none["positions_count"] == 0
    assert plan_none["unallocated_cash"] == 15000.0
    assert plan_none["total_allocated_capital"] == 0.0


def test_xtb_symbol_mapping_across_all_exchanges_and_selective_indicators() -> None:
    """Verify exchange suffix translation for all 16 XTB markets and selective indicator calculation."""
    from src.data.loader import _fill_missing_indicators_selectively
    from src.data.xtb_universe import map_xtb_symbol_to_db_tickers

    assert "AAPL" in map_xtb_symbol_to_db_tickers("AAPL.US")
    assert "BRK-B" in map_xtb_symbol_to_db_tickers("BRK_B.US")
    assert "CDR.WA" in map_xtb_symbol_to_db_tickers("CDR.PL")
    assert "12DA.DE" in map_xtb_symbol_to_db_tickers("12DA.DE")
    assert "AZN.L" in map_xtb_symbol_to_db_tickers("AZN.UK")
    assert "AIR.PA" in map_xtb_symbol_to_db_tickers("AIR.FR")
    assert "ASML.AS" in map_xtb_symbol_to_db_tickers("ASML.NL")
    assert "SAN.MC" in map_xtb_symbol_to_db_tickers("SAN.ES")
    assert "ISP.MI" in map_xtb_symbol_to_db_tickers("ISP.IT")
    assert "VOLV-B.ST" in map_xtb_symbol_to_db_tickers("VOLV_B.SE")
    assert "NESN.SW" in map_xtb_symbol_to_db_tickers("NESN.CH")
    assert "EQNR.OL" in map_xtb_symbol_to_db_tickers("EQNR.NO")
    assert "NOVO-B.CO" in map_xtb_symbol_to_db_tickers("NOVO_B.DK")
    assert "NOKIA.HE" in map_xtb_symbol_to_db_tickers("NOKIA.FI")
    assert "ABI.BR" in map_xtb_symbol_to_db_tickers("ABI.BE")
    assert "EDP.LS" in map_xtb_symbol_to_db_tickers("EDP.PT")
    assert "CEZ.PR" in map_xtb_symbol_to_db_tickers("CEZ.CZ")

    # Selective indicator calculation: stock 101 has custom indicators (rsi=77.7), stock 202 has NaN indicators
    df = _make_synthetic_stock_df(n_days=40, stocks=(101, 202))
    df.loc[df["stock_id"] == 101, "rsi"] = 77.7
    df.loc[df["stock_id"] == 202, "rsi"] = np.nan

    filled = _fill_missing_indicators_selectively(df)
    # Stock 101 must keep its exact DB value 77.7 without being overwritten, while Stock 202 gets computed RSI
    assert (filled.loc[filled["stock_id"] == 101, "rsi"] == 77.7).all()
    assert filled.loc[filled["stock_id"] == 202, "rsi"].notna().all()
