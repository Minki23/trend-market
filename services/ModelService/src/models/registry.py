from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.dummy import DummyClassifier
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
from sklearn.linear_model import (
    BayesianRidge,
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
from xgboost import XGBClassifier, XGBRegressor

from src.features.classification import DEFAULT_THRESHOLDS, assign_categories, get_category_midpoints, normalize_thresholds
from src.models.baseline import build_linear_regression, build_zero_baseline
from src.models.elastic_net import build_elastic_net_pipeline, get_elastic_net_param_candidates
from src.models.ridge import build_ridge_pipeline, get_ridge_param_candidates
from src.models.xgboost import (
    build_lightgbm_pipeline,
    build_random_forest_pipeline,
    build_xgboost_pipeline,
    get_gbdt_param_candidates,
)

try:
    from catboost import CatBoostClassifier, CatBoostRegressor  # type: ignore[import-untyped]

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False


MODEL_DISPLAY_NAMES: Dict[str, str] = {
    # Regression & Heuristic models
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
    # Native Multi-Class Classification models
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


def is_classification_model(model_key: str) -> bool:
    key = model_key.lower().strip()
    return key in CLASSIFICATION_MODEL_KEYS or key.endswith("_clf") or key.endswith("_classifier")


class MomentumBaselineRegressor(BaseEstimator, RegressorMixin):
    """Heuristic trend-following baseline that extrapolates weighted recent momentum
    (return_1d, return_2d, return_5d, ema_difference) scaled by learned shrinkage.
    """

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
            learned = float(np.dot(sig, yt) / denom)
            self.scale_ = float(np.clip(learned, -1.0, 1.0))
        else:
            self.scale_ = 0.1
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self._raw_signal(X) * self.scale_).astype(np.float64)


class MeanReversionBaselineRegressor(BaseEstimator, RegressorMixin):
    """Heuristic technical mean-reversion baseline using RSI (oversold < 30 / overbought > 70)
    and Bollinger position (< 0.2 vs > 0.8).
    """

    def __init__(self) -> None:
        self.amplitude_: float = 0.01

    def _raw_reversion_signal(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            n = len(X)
            rsi_sig = np.zeros(n, dtype=np.float64)
            if "rsi" in X.columns:
                rsi = X["rsi"].to_numpy(dtype=np.float64)
                rsi_sig = (50.0 - rsi) / 50.0  # positive when RSI < 50 (oversold), negative when RSI > 50
            boll_sig = np.zeros(n, dtype=np.float64)
            if "bollinger_position" in X.columns:
                bp = X["bollinger_position"].to_numpy(dtype=np.float64)
                boll_sig = 0.5 - np.clip(bp, -0.5, 1.5)
            return 0.6 * rsi_sig + 0.4 * boll_sig
        arr = np.asarray(X, dtype=np.float64)
        return -arr[:, 0] if arr.ndim == 2 and arr.shape[1] > 0 else np.zeros(len(arr))

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "MeanReversionBaselineRegressor":
        sig = self._raw_reversion_signal(X)
        yt = np.asarray(y, dtype=np.float64)
        denom = float(np.dot(sig, sig))
        if denom > 1e-12:
            learned = float(np.dot(sig, yt) / denom)
            self.amplitude_ = float(np.clip(abs(learned), 0.001, 0.25))
        else:
            self.amplitude_ = 0.01
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self._raw_reversion_signal(X) * self.amplitude_).astype(np.float64)


class CategoryClassifierWrapper(BaseEstimator, ClassifierMixin):
    """Wraps any scikit-learn/XGBoost/LightGBM/CatBoost classifier so that:
    1. It accepts either continuous returns y (converting them via `thresholds`) or 1-based category IDs `1..K`.
    2. It maps whatever subset of classes appears in the training fold onto contiguous 0-based indices `0..M-1`
       required by XGBClassifier/LGBMClassifier, and maps predictions back to 1-based category IDs `1..K`.
    3. `predict_proba(X)` always outputs a full `(n_samples, K)` probability matrix across all K categories `1..K`.
    4. `predict_expected_return(X)` computes the probability-weighted expected return using category midpoints.
    """

    def __init__(
        self,
        base_classifier: Any,
        thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    ) -> None:
        self.base_classifier = base_classifier
        self.thresholds = list(thresholds)

    def _prepare_targets(self, y: pd.Series | np.ndarray) -> np.ndarray:
        arr = np.asarray(y)
        norm_t = normalize_thresholds(self.thresholds)
        n_cats = len(norm_t) + 1
        # If y contains non-integers or values <= 0, treat as continuous returns and bin them
        if np.issubdtype(arr.dtype, np.floating) and (
            np.any(arr < 0.5) or not np.all(np.isclose(arr, np.round(arr)))
        ):
            return assign_categories(arr, thresholds=norm_t).astype(np.int32)
        cats = np.round(arr).astype(np.int32)
        return np.clip(cats, 1, n_cats)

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
        pred_idx = np.asarray(self.estimator_.predict(X), dtype=np.int32).ravel()
        pred_idx = np.clip(pred_idx, 0, len(self.present_classes_) - 1)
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
        full_proba = np.where(row_sums > 0, full_proba / np.maximum(row_sums, 1e-12), 1.0 / self.n_categories_)
        return full_proba

    def predict_expected_return(
        self,
        X: pd.DataFrame | np.ndarray,
        thresholds: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        eff_t = normalize_thresholds(thresholds if thresholds is not None else self.thresholds)
        proba = self.predict_proba(X)
        midpoints = get_category_midpoints(eff_t)
        if len(midpoints) == proba.shape[1]:
            return (proba @ midpoints).astype(np.float64)
        # Fallback if thresholds count changed dynamically at runtime
        orig_midpoints = get_category_midpoints(self.thresholds)
        return (proba @ orig_midpoints).astype(np.float64)


def build_model_pipeline(
    model_key: str,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    horizon: int = 2,
) -> Pipeline:
    """Construct a Pipeline for any supported regression, heuristic, ensemble, or native classification method."""
    key = model_key.lower().strip()
    p = dict(params or {})
    norm_t = normalize_thresholds(thresholds)

    # --- 1. Baselines & Heuristics ---
    if key in ("dummy", "baseline", "zero_baseline"):
        return build_zero_baseline()
    if key == "momentum_baseline":
        return Pipeline([("model", MomentumBaselineRegressor(horizon=horizon))])
    if key == "mean_reversion_baseline":
        return Pipeline([("model", MeanReversionBaselineRegressor())])

    # --- 2. Linear & Regularized Regression Models ---
    if key in ("linear_regression", "linear"):
        alpha = float(p.get("alpha", 1e-2))
        return build_linear_regression(alpha=alpha)
    if key == "ridge":
        alpha = float(p.get("alpha", 1.0))
        return build_ridge_pipeline(alpha=alpha, random_state=random_state)
    if key == "lasso":
        alpha = float(p.get("alpha", 0.001))
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Lasso(alpha=alpha, max_iter=300, tol=1e-2, random_state=random_state)),
            ]
        )
    if key == "elastic_net":
        alpha = float(p.get("alpha", 0.001))
        l1_ratio = float(p.get("l1_ratio", 0.5))
        return build_elastic_net_pipeline(alpha=alpha, l1_ratio=l1_ratio, random_state=random_state)
    if key == "bayesian_ridge":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", BayesianRidge(max_iter=200)),
            ]
        )
    if key == "huber":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    HuberRegressor(
                        epsilon=float(p.get("epsilon", 1.35)),
                        alpha=float(p.get("alpha", 1.0)),
                        max_iter=500,
                    ),
                ),
            ]
        )
    if key == "sgd_regressor":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SGDRegressor(
                        alpha=float(p.get("alpha", 0.001)),
                        penalty="l2",
                        max_iter=300,
                        tol=1e-3,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    # --- 3. Tree, Forest & Gradient Boosting Regression Models ---
    if key == "random_forest":
        return build_random_forest_pipeline(
            n_estimators=int(p.get("n_estimators", 80)),
            max_depth=int(p.get("max_depth", 8)),
            random_state=random_state,
        )
    if key == "extra_trees":
        return Pipeline(
            [
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=int(p.get("n_estimators", 80)),
                        max_depth=int(p.get("max_depth", 8)),
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                )
            ]
        )
    if key == "hist_gradient_boosting":
        return Pipeline(
            [
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_depth=int(p.get("max_depth", 5)),
                        learning_rate=float(p.get("learning_rate", 0.05)),
                        max_iter=int(p.get("max_iter", 120)),
                        random_state=random_state,
                    ),
                )
            ]
        )
    if key == "xgboost":
        return build_xgboost_pipeline(
            max_depth=int(p.get("max_depth", 4)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            n_estimators=int(p.get("n_estimators", 120)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            random_state=random_state,
        )
    if key == "lightgbm":
        return build_lightgbm_pipeline(
            max_depth=int(p.get("max_depth", 4)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            n_estimators=int(p.get("n_estimators", 120)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            random_state=random_state,
        )
    if key == "catboost":
        if HAS_CATBOOST:
            cb = CatBoostRegressor(
                depth=int(p.get("max_depth", 5)),
                learning_rate=float(p.get("learning_rate", 0.05)),
                iterations=int(p.get("n_estimators", 150)),
                random_seed=random_state,
                verbose=False,
                allow_writing_files=False,
            )
            return Pipeline([("model", cb)])
        # Graceful fallback to symmetric HistGradientBoosting if CatBoost C++ wheel is not installed
        return Pipeline(
            [
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_depth=int(p.get("max_depth", 6)),
                        learning_rate=float(p.get("learning_rate", 0.05)),
                        max_iter=int(p.get("n_estimators", 150)),
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                )
            ]
        )

    # --- 4. Neural & Ensemble Regression Models ---
    if key == "mlp_regressor":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=tuple(p.get("hidden_layer_sizes", (64, 32))),
                        alpha=float(p.get("alpha", 0.01)),
                        max_iter=int(p.get("max_iter", 60)),
                        early_stopping=True,
                        n_iter_no_change=5,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if key == "voting_regressor":
        estimators = [
            ("ridge", Ridge(alpha=1.0, solver="lsqr", random_state=random_state)),
            ("hgb", HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=100, random_state=random_state)),
            (
                "xgb",
                XGBRegressor(
                    max_depth=4,
                    learning_rate=0.05,
                    n_estimators=100,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    n_jobs=-1,
                    tree_method="hist",
                ),
            ),
            (
                "lgbm",
                LGBMRegressor(
                    max_depth=4,
                    num_leaves=15,
                    learning_rate=0.05,
                    n_estimators=100,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", VotingRegressor(estimators=estimators)),
            ]
        )

    # --- 5. Native Multi-Class Classification Models ---
    if key == "dummy_classifier":
        base = DummyClassifier(strategy=str(p.get("strategy", "prior")), random_state=random_state)
        return Pipeline([("model", CategoryClassifierWrapper(base, thresholds=norm_t))])
    if key == "logistic_regression":
        base = LogisticRegression(
            C=float(p.get("C", 1.0)),
            max_iter=200,
            class_weight=p.get("class_weight", "balanced"),
            random_state=random_state,
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", CategoryClassifierWrapper(base, thresholds=norm_t)),
            ]
        )
    if key == "sgd_classifier":
        base = SGDClassifier(
            loss="log_loss",
            alpha=float(p.get("alpha", 0.001)),
            max_iter=300,
            tol=1e-3,
            class_weight="balanced",
            random_state=random_state,
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", CategoryClassifierWrapper(base, thresholds=norm_t)),
            ]
        )
    if key == "random_forest_clf":
        base = RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 80)),
            max_depth=int(p.get("max_depth", 8)),
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline([("model", CategoryClassifierWrapper(base, thresholds=norm_t))])
    if key == "extra_trees_clf":
        base = ExtraTreesClassifier(
            n_estimators=int(p.get("n_estimators", 80)),
            max_depth=int(p.get("max_depth", 8)),
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline([("model", CategoryClassifierWrapper(base, thresholds=norm_t))])
    if key == "hist_gradient_boosting_clf":
        base = HistGradientBoostingClassifier(
            max_depth=int(p.get("max_depth", 5)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_iter=int(p.get("max_iter", 100)),
            random_state=random_state,
        )
        return Pipeline([("model", CategoryClassifierWrapper(base, thresholds=norm_t))])
    if key == "xgboost_clf":
        base = XGBClassifier(
            max_depth=int(p.get("max_depth", 4)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            n_estimators=int(p.get("n_estimators", 100)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="mlogloss",
        )
        return Pipeline([("model", CategoryClassifierWrapper(base, thresholds=norm_t))])
    if key == "lightgbm_clf":
        max_d = int(p.get("max_depth", 4))
        num_leaves = max(7, min(31, (2 ** max_d) - 1))
        base = LGBMClassifier(
            max_depth=max_d,
            num_leaves=num_leaves,
            learning_rate=float(p.get("learning_rate", 0.05)),
            n_estimators=int(p.get("n_estimators", 100)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        return Pipeline([("model", CategoryClassifierWrapper(base, thresholds=norm_t))])
    if key == "catboost_clf":
        if HAS_CATBOOST:
            base = CatBoostClassifier(
                depth=int(p.get("max_depth", 5)),
                learning_rate=float(p.get("learning_rate", 0.05)),
                iterations=int(p.get("n_estimators", 120)),
                random_seed=random_state,
                verbose=False,
                allow_writing_files=False,
            )
        else:
            base = HistGradientBoostingClassifier(
                max_depth=int(p.get("max_depth", 6)),
                learning_rate=float(p.get("learning_rate", 0.05)),
                max_iter=int(p.get("n_estimators", 120)),
                l2_regularization=1.0,
                random_state=random_state,
            )
        return Pipeline([("model", CategoryClassifierWrapper(base, thresholds=norm_t))])
    if key == "mlp_classifier":
        base = MLPClassifier(
            hidden_layer_sizes=tuple(p.get("hidden_layer_sizes", (64, 32))),
            alpha=float(p.get("alpha", 0.01)),
            max_iter=int(p.get("max_iter", 60)),
            early_stopping=True,
            n_iter_no_change=5,
            random_state=random_state,
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", CategoryClassifierWrapper(base, thresholds=norm_t)),
            ]
        )
    if key == "voting_classifier":
        estimators = [
            ("lr", LogisticRegression(C=1.0, max_iter=150, random_state=random_state)),
            ("hgb", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=80, random_state=random_state)),
            (
                "xgb",
                XGBClassifier(
                    max_depth=4,
                    learning_rate=0.05,
                    n_estimators=80,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    n_jobs=-1,
                    tree_method="hist",
                    eval_metric="mlogloss",
                ),
            ),
            (
                "lgbm",
                LGBMClassifier(
                    max_depth=4,
                    num_leaves=15,
                    learning_rate=0.05,
                    n_estimators=80,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
        base = VotingClassifier(estimators=estimators, voting="soft")
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", CategoryClassifierWrapper(base, thresholds=norm_t)),
            ]
        )

    raise ValueError(f"Unsupported model type: '{model_key}'")


def get_model_tuning_candidates(model_key: str, tuning_cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Return hyperparameter candidates for tuning on validation folds."""
    key = model_key.lower().strip()
    cfg = (tuning_cfg or {}).get(key, {})

    if key == "ridge":
        alphas = cfg.get("alpha", [0.01, 0.1, 1.0, 10.0, 100.0])
        return get_ridge_param_candidates(alphas)
    if key == "lasso":
        alphas = cfg.get("alpha", [0.0005, 0.001, 0.005, 0.01])
        return [{"alpha": float(a)} for a in alphas]
    if key == "elastic_net":
        alphas = cfg.get("alpha", [0.001, 0.01])
        l1s = cfg.get("l1_ratio", [0.5])
        return get_elastic_net_param_candidates(alphas, l1s)
    if key in ("xgboost", "lightgbm", "xgboost_clf", "lightgbm_clf"):
        return get_gbdt_param_candidates(
            max_depths=cfg.get("max_depth", [3, 5]),
            learning_rates=cfg.get("learning_rate", [0.05]),
            n_estimators_list=cfg.get("n_estimators", [100]),
            subsamples=cfg.get("subsample", [0.8]),
            colsample_bytrees=cfg.get("colsample_bytree", [0.8]),
        )
    if key == "logistic_regression":
        cs = cfg.get("C", [0.1, 1.0, 10.0])
        return [{"C": float(c)} for c in cs]
    return [{}]
