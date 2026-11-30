from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.exceptions import ConvergenceWarning, InconsistentVersionWarning
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LogisticRegression,
    Ridge,
    SGDClassifier,
    SGDRegressor,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Connection, Engine
from xgboost import XGBClassifier, XGBRegressor

from src.config.settings import (
    DEFAULT_THRESHOLDS,
    DatabaseConfig,
    Settings,
    assign_categories,
    get_category_midpoints,
    load_settings,
    logger,
    normalize_thresholds,
)
from src.simulation.xtb_universe import (
    enrich_company_name_from_xtb,
    get_xtb_tradable_tickers_list,
    load_xtb_tradable_universe,
)

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

try:
    from catboost import CatBoostClassifier, CatBoostRegressor  # type: ignore[import-untyped]

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False


MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "dummy": "ZeroBaseline",
    "momentum_baseline": "MomentumBaseline",
    "mean_reversion_baseline": "MeanReversionBaseline",
    "linear_regression": "LinearRegression",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "elastic_net": "ElasticNet",
    "bayesian_ridge": "BayesianRidge",
    "huber": "HuberRegressor",
    "sgd_regressor": "SGDRegressor",
    "random_forest": "RandomForest",
    "extra_trees": "ExtraTrees",
    "hist_gradient_boosting": "HistGradientBoosting",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "mlp_regressor": "MLPRegressor",
    "voting_regressor": "VotingEnsembleRegressor",
    "dummy_classifier": "DummyClassifier",
    "logistic_regression": "LogisticRegression",
    "sgd_classifier": "SGDClassifier",
    "random_forest_clf": "RandomForestClassifier",
    "extra_trees_clf": "ExtraTreesClassifier",
    "hist_gradient_boosting_clf": "HistGradientBoostingClassifier",
    "xgboost_clf": "XGBoostClassifier",
    "lightgbm_clf": "LightGBMClassifier",
    "catboost_clf": "CatBoostClassifier",
    "mlp_classifier": "MLPClassifier",
    "voting_classifier": "VotingEnsembleClassifier",
    "buy_and_hold": "Buy & Hold Benchmark",
}

CLASSIFICATION_MODEL_KEYS = {
    "dummy_classifier",
    "logistic_regression",
    "sgd_classifier",
    "random_forest_clf",
    "extra_trees_clf",
    "hist_gradient_boosting_clf",
    "xgboost_clf",
    "lightgbm_clf",
    "catboost_clf",
    "mlp_classifier",
    "voting_classifier",
}

NON_FEATURE_COLUMNS = {
    "indicator_id",
    "stock_id",
    "datetime",
    "ticker",
    "name",
    "sector",
    "market",
}


def is_classification_model(model_key: str) -> bool:
    key = model_key.lower().strip()
    return key in CLASSIFICATION_MODEL_KEYS or key.endswith("_clf") or key.endswith("_classifier")


class MomentumBaselineRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, horizon: int = 2) -> None:
        self.horizon = horizon
        self.scale_: float = 0.15

    def _raw_signal(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            r1 = X["return_1d"].to_numpy(dtype=np.float64) if "return_1d" in X.columns else np.zeros(len(X))
            r5 = X["return_5d"].to_numpy(dtype=np.float64) if "return_5d" in X.columns else r1
            ema_diff = (
                X["ema_difference"].to_numpy(dtype=np.float64) if "ema_difference" in X.columns else np.zeros(len(X))
            )
            return 0.50 * r1 + 0.30 * (r5 / 5.0) + 0.20 * ema_diff
        arr = np.asarray(X, dtype=np.float64)
        return arr[:, 0] if arr.ndim == 2 and arr.shape[1] > 0 else np.zeros(len(arr))

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "MomentumBaselineRegressor":
        sig = self._raw_signal(X)
        yt = np.asarray(y, dtype=np.float64)
        denom = float(np.dot(sig, sig))
        if denom > 1e-12:
            self.scale_ = float(np.clip(float(np.dot(sig, yt) / denom), -1.0, 1.0))
        else:
            self.scale_ = 0.1
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self._raw_signal(X) * self.scale_).astype(np.float64)


class MeanReversionBaselineRegressor(BaseEstimator, RegressorMixin):
    def __init__(self) -> None:
        self.amplitude_: float = 0.01

    def _raw_reversion_signal(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            n = len(X)
            rsi_sig = (50.0 - X["rsi"].to_numpy(dtype=np.float64)) / 50.0 if "rsi" in X.columns else np.zeros(n)
            boll_sig = (
                0.5 - np.clip(X["bollinger_position"].to_numpy(dtype=np.float64), -0.5, 1.5)
                if "bollinger_position" in X.columns
                else np.zeros(n)
            )
            return 0.6 * rsi_sig + 0.4 * boll_sig
        arr = np.asarray(X, dtype=np.float64)
        return -arr[:, 0] if arr.ndim == 2 and arr.shape[1] > 0 else np.zeros(len(arr))

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "MeanReversionBaselineRegressor":
        sig = self._raw_reversion_signal(X)
        yt = np.asarray(y, dtype=np.float64)
        denom = float(np.dot(sig, sig))
        if denom > 1e-12:
            self.amplitude_ = float(np.clip(abs(float(np.dot(sig, yt) / denom)), 0.001, 0.25))
        else:
            self.amplitude_ = 0.01
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self._raw_reversion_signal(X) * self.amplitude_).astype(np.float64)


class CategoryClassifierWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, base_classifier: Any, thresholds: Sequence[float] = DEFAULT_THRESHOLDS) -> None:
        self.base_classifier = base_classifier
        self.thresholds = list(thresholds)

    def _prepare_targets(self, y: pd.Series | np.ndarray) -> np.ndarray:
        arr = np.asarray(y)
        norm_t = normalize_thresholds(self.thresholds)
        n_cats = len(norm_t) + 1
        if np.issubdtype(arr.dtype, np.floating) and (
            np.any(arr < 0.5) or not np.all(np.isclose(arr, np.round(arr)))
        ):
            return np.asarray(assign_categories(arr, thresholds=norm_t), dtype=np.int32)
        return np.clip(np.round(arr).astype(np.int32), 1, n_cats)

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "CategoryClassifierWrapper":
        norm_t = normalize_thresholds(self.thresholds)
        self.n_categories_ = len(norm_t) + 1
        self.classes_ = np.arange(1, self.n_categories_ + 1, dtype=np.int32)
        y_cats = self._prepare_targets(y)
        unique_present = np.sort(np.unique(y_cats))
        self.present_classes_ = unique_present
        if len(unique_present) <= 1:
            self.constant_class_ = int(unique_present[0]) if len(unique_present) == 1 else (self.n_categories_ + 1) // 2
            self.estimator_ = None
            return self
        self.constant_class_ = None
        class_to_idx = {int(c): idx for idx, c in enumerate(unique_present)}
        y_idx = np.array([class_to_idx[int(c)] for c in y_cats], dtype=np.int32)
        self.estimator_ = clone(self.base_classifier)
        self.estimator_.fit(X, y_idx)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if getattr(self, "estimator_", None) is None:
            return np.full(len(X), self.constant_class_, dtype=np.int32)
        pred_idx = np.clip(np.asarray(self.estimator_.predict(X), dtype=np.int32).ravel(), 0, len(self.present_classes_) - 1)
        return self.present_classes_[pred_idx].astype(np.int32)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        n = len(X)
        full_proba = np.zeros((n, self.n_categories_), dtype=np.float64)
        if getattr(self, "estimator_", None) is None:
            full_proba[:, self.constant_class_ - 1] = 1.0
            return full_proba
        if hasattr(self.estimator_, "predict_proba"):
            sub_proba = np.asarray(self.estimator_.predict_proba(X), dtype=np.float64)
            for idx, c in enumerate(self.present_classes_):
                if idx < sub_proba.shape[1]:
                    full_proba[:, int(c) - 1] = sub_proba[:, idx]
        else:
            preds = self.predict(X)
            for i, c in enumerate(preds):
                full_proba[i, int(c) - 1] = 1.0
        row_sums = full_proba.sum(axis=1, keepdims=True)
        return np.where(row_sums > 0, full_proba / np.maximum(row_sums, 1e-12), 1.0 / self.n_categories_)


def build_model_pipeline(
    model_key: str,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    horizon: int = 2,
) -> Pipeline:
    key = model_key.lower().strip()
    p = dict(params or {})
    norm_t = normalize_thresholds(thresholds)

    if key in ("dummy", "baseline", "zero_baseline"):
        return Pipeline([("model", DummyRegressor(strategy="constant", constant=0.0))])
    if key == "momentum_baseline":
        return Pipeline([("model", MomentumBaselineRegressor(horizon=horizon))])
    if key == "mean_reversion_baseline":
        return Pipeline([("model", MeanReversionBaselineRegressor())])
    if key in ("linear_regression", "linear"):
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=float(p.get("alpha", 0.05)), solver="svd"))])
    if key == "ridge":
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=float(p.get("alpha", 1.0)), random_state=random_state))])
    if key == "lasso":
        return Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=float(p.get("alpha", 0.001)), max_iter=300, tol=1e-2, random_state=random_state))])
    if key == "elastic_net":
        return Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(alpha=float(p.get("alpha", 0.001)), l1_ratio=float(p.get("l1_ratio", 0.5)), max_iter=300, random_state=random_state))])
    if key == "bayesian_ridge":
        return Pipeline([("scaler", StandardScaler()), ("model", BayesianRidge(max_iter=200))])
    if key == "huber":
        return Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(epsilon=float(p.get("epsilon", 1.35)), alpha=float(p.get("alpha", 1.0)), max_iter=400))])
    if key == "sgd_regressor":
        return Pipeline([("scaler", StandardScaler()), ("model", SGDRegressor(alpha=float(p.get("alpha", 0.005)), penalty="l2", max_iter=300, tol=1e-3, random_state=random_state))])
    if key == "random_forest":
        return Pipeline([("model", RandomForestRegressor(n_estimators=int(p.get("n_estimators", 60)), max_depth=int(p.get("max_depth", 6)), random_state=random_state, n_jobs=-1))])
    if key == "extra_trees":
        return Pipeline([("model", ExtraTreesRegressor(n_estimators=int(p.get("n_estimators", 60)), max_depth=int(p.get("max_depth", 6)), random_state=random_state, n_jobs=-1))])
    if key == "hist_gradient_boosting":
        return Pipeline([("model", HistGradientBoostingRegressor(max_depth=int(p.get("max_depth", 5)), learning_rate=float(p.get("learning_rate", 0.05)), max_iter=int(p.get("max_iter", 90)), random_state=random_state))])
    if key == "xgboost":
        return Pipeline([("model", XGBRegressor(max_depth=int(p.get("max_depth", 4)), learning_rate=float(p.get("learning_rate", 0.05)), n_estimators=int(p.get("n_estimators", 90)), subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1, tree_method="hist"))])
    if key == "lightgbm":
        return Pipeline([("model", LGBMRegressor(max_depth=4, num_leaves=15, learning_rate=0.05, n_estimators=90, subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1, verbose=-1))])
    if key == "catboost":
        if HAS_CATBOOST:
            return Pipeline([("model", CatBoostRegressor(depth=5, learning_rate=0.05, iterations=100, random_seed=random_state, verbose=False, allow_writing_files=False))])
        return Pipeline([("model", HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=random_state))])
    if key == "mlp_regressor":
        return Pipeline([("scaler", StandardScaler()), ("model", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=50, early_stopping=True, n_iter_no_change=5, random_state=random_state))])
    if key == "voting_regressor":
        estimators = [
            ("ridge", Ridge(alpha=1.0, random_state=random_state)),
            ("hgb", HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=80, random_state=random_state)),
            ("xgb", XGBRegressor(max_depth=4, learning_rate=0.05, n_estimators=80, subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1, tree_method="hist")),
            ("lgbm", LGBMRegressor(max_depth=4, num_leaves=15, learning_rate=0.05, n_estimators=80, subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1, verbose=-1)),
        ]
        return Pipeline([("scaler", StandardScaler()), ("model", VotingRegressor(estimators=estimators))])

    # Classification models
    if key == "dummy_classifier":
        return Pipeline([("model", CategoryClassifierWrapper(DummyClassifier(strategy="prior", random_state=random_state), thresholds=norm_t))])
    if key == "logistic_regression":
        return Pipeline([("scaler", StandardScaler()), ("model", CategoryClassifierWrapper(LogisticRegression(C=1.0, max_iter=200, class_weight="balanced", random_state=random_state), thresholds=norm_t))])
    if key == "sgd_classifier":
        return Pipeline([("scaler", StandardScaler()), ("model", CategoryClassifierWrapper(SGDClassifier(loss="log_loss", alpha=0.001, max_iter=250, class_weight="balanced", random_state=random_state), thresholds=norm_t))])
    if key == "random_forest_clf":
        return Pipeline([("model", CategoryClassifierWrapper(RandomForestClassifier(n_estimators=60, max_depth=6, class_weight="balanced_subsample", random_state=random_state, n_jobs=-1), thresholds=norm_t))])
    if key == "extra_trees_clf":
        return Pipeline([("model", CategoryClassifierWrapper(ExtraTreesClassifier(n_estimators=60, max_depth=6, class_weight="balanced_subsample", random_state=random_state, n_jobs=-1), thresholds=norm_t))])
    if key == "hist_gradient_boosting_clf":
        return Pipeline([("model", CategoryClassifierWrapper(HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=80, random_state=random_state), thresholds=norm_t))])
    if key == "xgboost_clf":
        return Pipeline([("model", CategoryClassifierWrapper(XGBClassifier(max_depth=4, learning_rate=0.05, n_estimators=80, subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1, tree_method="hist", eval_metric="mlogloss"), thresholds=norm_t))])
    if key == "lightgbm_clf":
        return Pipeline([("model", CategoryClassifierWrapper(LGBMClassifier(max_depth=4, num_leaves=15, learning_rate=0.05, n_estimators=80, subsample=0.8, colsample_bytree=0.8, class_weight="balanced", random_state=random_state, n_jobs=-1, verbose=-1), thresholds=norm_t))])
    if key == "catboost_clf":
        if HAS_CATBOOST:
            base = CatBoostClassifier(depth=5, learning_rate=0.05, iterations=90, random_seed=random_state, verbose=False, allow_writing_files=False)
        else:
            base = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=90, l2_regularization=1.0, random_state=random_state)
        return Pipeline([("model", CategoryClassifierWrapper(base, thresholds=norm_t))])
    if key == "mlp_classifier":
        return Pipeline([("scaler", StandardScaler()), ("model", CategoryClassifierWrapper(MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=50, early_stopping=True, n_iter_no_change=5, random_state=random_state), thresholds=norm_t))])
    if key == "voting_classifier":
        estimators = [
            ("lr", LogisticRegression(C=1.0, max_iter=150, random_state=random_state)),
            ("hgb", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=70, random_state=random_state)),
            ("xgb", XGBClassifier(max_depth=4, learning_rate=0.05, n_estimators=70, subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1, tree_method="hist", eval_metric="mlogloss")),
            ("lgbm", LGBMClassifier(max_depth=4, num_leaves=15, learning_rate=0.05, n_estimators=70, subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1, verbose=-1)),
        ]
        return Pipeline([("scaler", StandardScaler()), ("model", CategoryClassifierWrapper(VotingClassifier(estimators=estimators, voting="soft"), thresholds=norm_t))])

    raise ValueError(f"Unsupported model type: '{model_key}'")


def extract_pipeline_predictions(
    pipeline: Any,
    X: pd.DataFrame,
    thresholds: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    norm_t = normalize_thresholds(thresholds)
    model_step = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
    if isinstance(model_step, CategoryClassifierWrapper):
        pred_cats = np.asarray(pipeline.predict(X), dtype=np.int32).ravel()
        if hasattr(pipeline, "predict_proba"):
            proba = np.asarray(pipeline.predict_proba(X), dtype=np.float64)
            midpoints = get_category_midpoints(norm_t)
            if proba.shape[1] == len(midpoints):
                pred_rets = (proba @ midpoints).astype(np.float64)
            else:
                orig_midpoints = get_category_midpoints(model_step.thresholds)
                pred_rets = (proba @ orig_midpoints).astype(np.float64)
        else:
            midpoints = get_category_midpoints(norm_t)
            idx = np.clip(pred_cats - 1, 0, len(midpoints) - 1)
            pred_rets = midpoints[idx].astype(np.float64)
        return pred_rets, pred_cats

    pred_rets = np.asarray(pipeline.predict(X), dtype=np.float64).ravel()
    pred_rets = np.clip(np.nan_to_num(pred_rets, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    pred_cats = np.asarray(assign_categories(pred_rets, thresholds=norm_t), dtype=np.int32)
    return pred_rets, pred_cats


def compute_indicators_from_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    work = df.sort_values(["stock_id", "datetime"], ascending=[True, True]).reset_index(drop=True)
    frames: List[pd.DataFrame] = []
    for _, grp in work.groupby("stock_id", sort=False):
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
        obv = (vol * np.sign(delta.fillna(0.0))).cumsum().astype(np.int64)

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


def engineer_simulation_features(
    raw_df: pd.DataFrame,
    horizon: int = 2,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> tuple[pd.DataFrame, List[str]]:
    """Compute technical, return, volatility, lag (1..20d), and forward return/price columns for simulation."""
    if raw_df.empty:
        return raw_df.copy(), []

    work = raw_df.sort_values(["stock_id", "datetime"], ascending=[True, True]).reset_index(drop=True)
    work["datetime"] = pd.to_datetime(work["datetime"])
    if "rsi" not in work.columns or work["rsi"].isna().any() or "macd" not in work.columns or work["macd"].isna().any():
        work = compute_indicators_from_ohlcv(work)

    grouped_close = work.groupby("stock_id", sort=False)["close"]
    for w in (1, 2, 3, 5, 10, 20):
        lagged = grouped_close.shift(w)
        work[f"return_{w}d"] = np.where(lagged > 0, (work["close"] / lagged) - 1.0, np.nan)

    grouped_ret1 = work.groupby("stock_id", sort=False)["return_1d"]
    for w in (5, 10, 20):
        work[f"volatility_{w}d"] = grouped_ret1.rolling(window=w, min_periods=w).std().reset_index(level=0, drop=True)

    safe_close = np.where(work["close"] != 0, work["close"], np.nan)
    work["ema_12_distance"] = (work["ema_12"] - work["close"]) / safe_close
    work["ema_26_distance"] = (work["ema_26"] - work["close"]) / safe_close
    work["ema_difference"] = (work["ema_12"] - work["ema_26"]) / safe_close

    band_span = work["bollinger_upper"] - work["bollinger_lower"]
    valid_b = work["close"].notna() & work["bollinger_lower"].notna() & work["bollinger_upper"].notna()
    nonzero_b = valid_b & (np.abs(band_span) > 1e-12)
    pos = np.full(len(work), np.nan, dtype=np.float64)
    pos[valid_b & ~nonzero_b] = 0.5
    pos[nonzero_b] = (work.loc[nonzero_b, "close"] - work.loc[nonzero_b, "bollinger_lower"]) / band_span.loc[nonzero_b]
    work["bollinger_position"] = pos

    vol_f = work["volume"].fillna(0).astype(np.float64)
    g_vol = vol_f.groupby(work["stock_id"], sort=False)
    prev_vol = g_vol.shift(1)
    work["volume_change"] = np.where(prev_vol > 0, (vol_f / prev_vol) - 1.0, 0.0)
    work["volume_ma_5"] = g_vol.rolling(5, min_periods=3).mean().reset_index(level=0, drop=True)
    work["volume_ma_20"] = g_vol.rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
    work["volume_ratio"] = np.where(work["volume_ma_20"] > 0, vol_f / work["volume_ma_20"], 1.0)

    g_rsi = work.groupby("stock_id", sort=False)["rsi"]
    work["rsi_change_1d"] = work["rsi"] - g_rsi.shift(1)
    work["rsi_change_5d"] = work["rsi"] - g_rsi.shift(5)

    work["macd_difference"] = work["macd"] - work["macd_signal"]
    g_macd = work.groupby("stock_id", sort=False)["macd"]
    work["macd_change_1d"] = work["macd"] - g_macd.shift(1)
    work["macd_change_5d"] = work["macd"] - g_macd.shift(5)

    obv_f = work["obv"].fillna(0).astype(np.float64)
    g_obv = obv_f.groupby(work["stock_id"], sort=False)
    work["obv_change_1d"] = obv_f - g_obv.shift(1)
    work["obv_change_5d"] = obv_f - g_obv.shift(5)
    work["obv_change_20d"] = obv_f - g_obv.shift(20)

    work["stock_log_price"] = np.log1p(np.maximum(work["close"], 0.0))
    log_vol = np.log1p(np.maximum(vol_f, 0.0))
    work["stock_log_volume_ma_20"] = (
        log_vol.groupby(work["stock_id"], sort=False).rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
    )
    work["stock_mean_return_20d"] = (
        grouped_ret1.rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
    )

    lag_cols = [
        "rsi",
        "macd",
        "macd_hist",
        "atr",
        "bollinger_position",
        "bollinger_width",
        "ema_difference",
        "return_1d",
        "return_5d",
        "volume_ratio",
    ]
    present_lags = [c for c in lag_cols if c in work.columns]
    g_lags = work.groupby("stock_id", sort=False)[present_lags]
    lag_frames = {}
    for k in (1, 2, 3, 5, 10, 20):
        shifted = g_lags.shift(k)
        for col in present_lags:
            lag_frames[f"{col}_lag_{k}"] = shifted[col]
    work = pd.concat([work, pd.DataFrame(lag_frames, index=work.index)], axis=1)

    # Forward target return and exit price for simulation (plus 1d and 2d targets for multi-horizon ranking)
    h = int(max(1, horizon))
    g_close_fwd = work.groupby("stock_id", sort=False)["close"]
    for h_cand in sorted({1, 2, h}):
        fc = g_close_fwd.shift(-h_cand)
        work[f"target_{h_cand}d"] = np.where(work["close"] > 0, (fc / work["close"]) - 1.0, np.nan)
    future_close = g_close_fwd.shift(-h)
    future_dt = work.groupby("stock_id", sort=False)["datetime"].shift(-h)
    work["future_exit_close"] = future_close
    work["future_exit_datetime"] = future_dt

    # Forward min low & max high across the holding horizon [t+1 .. t+h] for stop-loss / take-profit simulation
    high_s = work["high"] if "high" in work.columns else work["close"]
    low_s = work["low"] if "low" in work.columns else work["close"]
    g_high = work.groupby("stock_id", sort=False)[high_s.name]
    g_low = work.groupby("stock_id", sort=False)[low_s.name]
    fwd_highs = [g_high.shift(-step) for step in range(1, h + 1)]
    fwd_lows = [g_low.shift(-step) for step in range(1, h + 1)]
    work["forward_max_high"] = pd.concat(fwd_highs, axis=1).max(axis=1)
    work["forward_min_low"] = pd.concat(fwd_lows, axis=1).min(axis=1)

    feature_cols: List[str] = []
    for col in work.columns:
        if (
            col in NON_FEATURE_COLUMNS
            or col.startswith("target_")
            or col.startswith("future_")
            or col.startswith("forward_")
        ):
            continue
        if pd.api.types.is_numeric_dtype(work[col]) or pd.api.types.is_bool_dtype(work[col]):
            feature_cols.append(col)

    work[feature_cols] = work[feature_cols].replace([np.inf, -np.inf], np.nan)
    required = feature_cols + [f"target_{h}d", "future_exit_close"]
    work = work.dropna(subset=required).reset_index(drop=True)
    return work, feature_cols


class SimulationDataLoader:
    """Connects to PostgreSQL and loads historical OHLCV + indicators for simulation backtests,
    using direct B-tree index joins and an in-memory freshness-checked DataFrame cache.
    """

    _SHARED_ENGINE: Optional[Engine] = None
    _SHARED_SCHEMA_INFO: Optional[Dict[str, str]] = None
    _HISTORY_CACHE: Dict[Tuple[Any, ...], Tuple[Tuple[Any, ...], pd.DataFrame]] = {}

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or load_settings()
        self._engine: Optional[Engine] = None
        self._schema_info: Optional[Dict[str, str]] = None

    @property
    def engine(self) -> Engine:
        if SimulationDataLoader._SHARED_ENGINE is None:
            SimulationDataLoader._SHARED_ENGINE = create_engine(
                self.settings.database.sqlalchemy_url,
                pool_size=max(5, self.settings.database.pool_size),
                max_overflow=max(10, self.settings.database.max_overflow),
                pool_pre_ping=True,
            )
        return SimulationDataLoader._SHARED_ENGINE

    @contextmanager
    def connection(self) -> Generator[Connection, None, None]:
        with self.engine.connect() as conn:
            yield conn

    @property
    def schema_info(self) -> Dict[str, str]:
        if SimulationDataLoader._SHARED_SCHEMA_INFO is None:
            inspector = inspect(self.engine)
            tables = set(inspector.get_table_names())
            ind_table = "technical_indicators" if "technical_indicators" in tables else "indicators"
            price_table = "stock_prices" if "stock_prices" in tables else "stock_price"
            price_cols = {c["name"] for c in inspector.get_columns(price_table)}
            price_date_col = "date_time" if "date_time" in price_cols else "datetime"
            try:
                with self.engine.begin() as conn:
                    conn.execute(
                        text(
                            f"CREATE INDEX IF NOT EXISTS idx_sim_prices_stock_dt ON {price_table} (stock_id, {price_date_col});"
                        )
                    )
                    conn.execute(
                        text(
                            f"CREATE INDEX IF NOT EXISTS idx_sim_prices_dt ON {price_table} ({price_date_col});"
                        )
                    )
                    conn.execute(
                        text(
                            f"CREATE INDEX IF NOT EXISTS idx_sim_ind_stock_dt ON {ind_table} (stock_id, datetime);"
                        )
                    )
            except Exception:
                pass
            SimulationDataLoader._SHARED_SCHEMA_INFO = {
                "indicator_table": ind_table,
                "price_table": price_table,
                "price_date_col": price_date_col,
            }
        return SimulationDataLoader._SHARED_SCHEMA_INFO

    def get_available_stocks(
        self,
        min_rows: int = 45,
        limit: Optional[int] = None,
        xtb_only: bool = True,
    ) -> List[Dict[str, Any]]:
        price_tbl = self.schema_info["price_table"]
        limit_sql = f"LIMIT {int(limit)}" if (limit is not None and int(limit) > 0) else ""
        xtb_tickers = get_xtb_tradable_tickers_list(exclude_close_only=True) if xtb_only else []
        xtb_universe = load_xtb_tradable_universe(exclude_close_only=True) if xtb_only else {}
        where_sql = "WHERE UPPER(s.ticker) = ANY(:xtb_tickers)" if xtb_tickers else ""
        params: Dict[str, Any] = {"min_rows": int(min_rows)}
        if xtb_tickers:
            params["xtb_tickers"] = xtb_tickers

        with self.connection() as conn:
            rows = conn.execute(
                text(
                    f"""
                    SELECT s.stock_id, s.ticker, COALESCE(s.short_name, s.long_name, s.ticker) AS name, COUNT(*) AS rows_cnt
                    FROM {price_tbl} p
                    JOIN stocks s ON s.stock_id = p.stock_id
                    {where_sql}
                    GROUP BY s.stock_id, s.ticker, s.short_name, s.long_name
                    HAVING COUNT(*) >= :min_rows
                    ORDER BY s.ticker ASC
                    {limit_sql}
                    """
                ),
                params,
            ).fetchall()

        if not rows and xtb_only and xtb_tickers:
            return self.get_available_stocks(min_rows=min_rows, limit=limit, xtb_only=False)

        return [
            {
                "stock_id": int(r[0]),
                "ticker": str(r[1]),
                "xtb_symbol": (xtb_universe.get(str(r[1]).upper()) or {}).get("xtb_symbol", str(r[1])),
                "name": enrich_company_name_from_xtb(str(r[1]), str(r[2])),
                "rows": int(r[3]),
            }
            for r in rows
        ]

    def load_simulation_history(
        self,
        stock_ids: Optional[Sequence[int]] = None,
        max_stocks: Optional[int] = None,
        lookback_days: int = 320,
        xtb_only: bool = True,
    ) -> pd.DataFrame:
        price_tbl = self.schema_info["price_table"]
        ind_tbl = self.schema_info["indicator_table"]
        dt_col = self.schema_info["price_date_col"]

        if not stock_ids:
            avail = self.get_available_stocks(min_rows=45, limit=max_stocks, xtb_only=xtb_only)
            target_ids = [s["stock_id"] for s in avail]
        else:
            target_ids = [int(x) for x in stock_ids]

        if not target_ids:
            return pd.DataFrame()

        eff_lookback = max(int(lookback_days), 180)
        cache_key = (tuple(sorted(target_ids)), eff_lookback, bool(xtb_only))

        with self.connection() as conn:
            state_row = conn.execute(
                text(
                    f"""
                    SELECT
                        (SELECT MAX({dt_col}) FROM {price_tbl} WHERE stock_id = ANY(:sids)) AS max_p_dt,
                        (SELECT MAX(datetime) FROM {ind_tbl} WHERE stock_id = ANY(:sids)) AS max_i_dt
                    """
                ),
                {"sids": target_ids},
            ).fetchone()

        if not state_row or state_row[0] is None:
            return pd.DataFrame()

        db_version_token = (str(state_row[0]), str(state_row[1]))
        cached_entry = SimulationDataLoader._HISTORY_CACHE.get(cache_key)
        if cached_entry is not None and cached_entry[0] == db_version_token:
            return cached_entry[1].copy()

        max_dt = pd.Timestamp(state_row[0])
        cutoff_dt = (max_dt - pd.Timedelta(days=eff_lookback)).strftime("%Y-%m-%d")

        # Single indexed query joining stocks + stock_prices + technical_indicators on direct (stock_id, datetime) B-tree index
        sql = text(
            f"""
            SELECT
                p.stock_id,
                s.ticker,
                COALESCE(s.short_name, s.long_name, s.ticker) AS name,
                p.{dt_col} AS datetime,
                p.open,
                p.high,
                p.low,
                p.close,
                p.volume,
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
                COALESCE(i.two_crows, FALSE) AS two_crows
            FROM {price_tbl} p
            JOIN stocks s ON s.stock_id = p.stock_id
            LEFT JOIN {ind_tbl} i
                ON i.stock_id = p.stock_id
                AND i.datetime = p.{dt_col}
            WHERE p.stock_id = ANY(:sids)
              AND p.{dt_col} >= :start_date
            ORDER BY p.stock_id ASC, p.{dt_col} ASC
            """
        )
        with self.connection() as conn:
            df = pd.read_sql(sql, conn, params={"sids": target_ids, "start_date": cutoff_dt})

        if not df.empty:
            df["datetime"] = pd.to_datetime(df["datetime"])
            if "ticker" in df.columns and "name" in df.columns:
                unique_pairs = df[["ticker", "name"]].drop_duplicates()
                enriched_map = {
                    str(r["ticker"]): enrich_company_name_from_xtb(str(r["ticker"]), str(r["name"]))
                    for r in unique_pairs.to_dict(orient="records")
                }
                df["name"] = df["ticker"].map(lambda t: enriched_map.get(str(t), str(t)))
            # Only compute fallback OHLCV indicators for the subset of stocks that actually have missing indicator values
            na_mask = df["rsi"].isna() | df["macd"].isna() | df["sma_20"].isna()
            if na_mask.any():
                missing_sids = df.loc[na_mask, "stock_id"].unique()
                if len(missing_sids) == df["stock_id"].nunique():
                    df = compute_indicators_from_ohlcv(df)
                else:
                    sub_mask = df["stock_id"].isin(missing_sids)
                    fixed_sub = compute_indicators_from_ohlcv(df.loc[sub_mask].copy())
                    df = pd.concat([df.loc[~sub_mask], fixed_sub], ignore_index=True).sort_values(
                        ["stock_id", "datetime"], ascending=[True, True]
                    ).reset_index(drop=True)

            if len(SimulationDataLoader._HISTORY_CACHE) >= 8:
                SimulationDataLoader._HISTORY_CACHE.clear()
            SimulationDataLoader._HISTORY_CACHE[cache_key] = (db_version_token, df)
        return df.copy()

    def close(self) -> None:
        # Keep shared connection pool alive across requests for fast connection reuse
        pass
