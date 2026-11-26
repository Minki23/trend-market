from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config.settings import Settings, load_settings, logger
from src.data.loader import DataLoader
from src.dataset.builder import DatasetBuilder, get_feature_columns
from src.features.classification import (
    assign_categories,
    describe_all_categories,
    format_category_label,
    get_category_midpoints,
    normalize_thresholds,
)
from src.models.registry import (
    CategoryClassifierWrapper,
    MODEL_DISPLAY_NAMES,
    build_model_pipeline,
    is_classification_model,
)
from src.training.evaluation import compute_metrics
from src.training.validation import extract_pipeline_predictions


class StockPredictor:
    """Loads a persisted model pipeline and metadata to perform single-stock, multi-stock,
    multi-horizon (e.g. 1d & 2d), category classification (1..K), and ranked predictions.
    """

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        model_key: Optional[str] = None,
        horizon: Optional[int] = None,
        thresholds: Optional[Sequence[float]] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.requested_horizon = horizon
        self.thresholds = normalize_thresholds(
            thresholds if thresholds is not None else self.settings.classification.thresholds
        )
        self.model_dir = self._resolve_model_dir(model_dir, model_key, horizon=horizon)
        self.model_path = self.model_dir / "model.joblib"
        self.metadata_path = self.model_dir / "metadata.json"

        if not self.model_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Persisted model or metadata not found in {self.model_dir}. Run training first."
            )

        self.pipeline = joblib.load(self.model_path)
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata: Dict[str, Any] = json.load(f)

        self.model_key: str = str(self.metadata.get("model_key", model_key or self.model_dir.name))
        self.model_name: str = str(self.metadata.get("model", MODEL_DISPLAY_NAMES.get(self.model_key, self.model_key)))
        self.model_type: str = str(
            self.metadata.get("model_type", "classification" if is_classification_model(self.model_key) else "regression")
        )
        self.feature_cols: List[str] = list(self.metadata["features"])
        self.horizon: int = int(
            horizon if horizon is not None else self.metadata.get("target_horizon", self.settings.target.horizon)
        )
        self.lookback: int = int(self.metadata.get("lookback", self.settings.features.lookback))
        self.builder = DatasetBuilder(self.settings)

    def _resolve_model_dir(
        self,
        model_dir: Optional[Path],
        model_key: Optional[str],
        horizon: Optional[int] = None,
    ) -> Path:
        if model_dir is not None:
            return Path(model_dir)
        base = self.settings.models_dir
        key = model_key.lower().strip() if model_key else None

        # 1. If horizon and model_key are specified, check models/horizon_{h}d/{model_key}
        if horizon is not None and key:
            h_cand = base / f"horizon_{int(horizon)}d" / key
            if (h_cand / "model.joblib").exists():
                return h_cand

        # 2. If only horizon is specified, look in models/horizon_{h}d/ for default or most recent model
        if horizon is not None and not key:
            h_base = base / f"horizon_{int(horizon)}d"
            def_key = str(self.settings.model.get("type", "ridge")).lower()
            if (h_base / def_key / "model.joblib").exists():
                return h_base / def_key
            if h_base.exists():
                subdirs = [d for d in h_base.iterdir() if d.is_dir() and (d / "model.joblib").exists()]
                if subdirs:
                    subdirs.sort(key=lambda d: (d / "model.joblib").stat().st_mtime, reverse=True)
                    return subdirs[0]

        # 3. Check flat models/{model_key} or default horizon directory
        if key:
            def_h_cand = base / f"horizon_{self.settings.target.horizon}d" / key
            if (def_h_cand / "model.joblib").exists():
                return def_h_cand
            candidate = base / key
            if (candidate / "model.joblib").exists():
                return candidate

        default_dir = base / str(self.settings.model.get("type", "ridge")).lower()
        if (default_dir / "model.joblib").exists():
            return default_dir

        if base.exists():
            subdirs = [
                d
                for d in base.iterdir()
                if d.is_dir() and not d.name.startswith("horizon_") and (d / "model.joblib").exists()
            ]
            if subdirs:
                subdirs.sort(key=lambda d: (d / "model.joblib").stat().st_mtime, reverse=True)
                return subdirs[0]
        return default_dir

    def predict_from_processed_latest(
        self,
        latest_df: pd.DataFrame,
        thresholds: Optional[Sequence[float]] = None,
    ) -> pd.DataFrame:
        """Predict returns, directions, categories (1..K), and class probabilities from an already-engineered latest DataFrame."""
        eff_t = normalize_thresholds(thresholds if thresholds is not None else self.thresholds)
        if latest_df.empty:
            return pd.DataFrame(
                columns=[
                    "stock_id",
                    "datetime",
                    "model_key",
                    "model_name",
                    "model_type",
                    "horizon",
                    "predicted_return",
                    "predicted_direction",
                    "predicted_category",
                    "category_label",
                    "category_probabilities",
                ]
            )

        missing_feats = [c for c in self.feature_cols if c not in latest_df.columns]
        if missing_feats:
            raise ValueError(f"Engineered data is missing model features: {missing_feats}")

        X_latest = latest_df[self.feature_cols].copy()
        model_step = self.pipeline.named_steps.get("model") if hasattr(self.pipeline, "named_steps") else None

        proba_dicts: List[Optional[Dict[str, float]]] = [None] * len(X_latest)
        if isinstance(model_step, CategoryClassifierWrapper):
            preds, pred_cats = extract_pipeline_predictions(self.pipeline, X_latest, thresholds=eff_t)
            preds = preds.astype(np.float64)
            if hasattr(self.pipeline, "predict_proba"):
                proba_mat = np.asarray(self.pipeline.predict_proba(X_latest), dtype=np.float64)
                proba_dicts = [
                    {f"category_{c}": round(float(row[c - 1]), 4) for c in range(1, proba_mat.shape[1] + 1)}
                    for row in proba_mat
                ]
        else:
            preds = np.asarray(self.pipeline.predict(X_latest), dtype=np.float64).ravel()
            pred_cats = assign_categories(preds, thresholds=eff_t)

        cat_labels = [format_category_label(int(c), thresholds=eff_t) for c in pred_cats]
        directions = np.where(preds >= 0.0, "UP", "DOWN")

        result = pd.DataFrame(
            {
                "stock_id": latest_df["stock_id"].astype(int),
                "datetime": pd.to_datetime(latest_df["datetime"]).dt.strftime("%Y-%m-%d"),
                "model_key": self.model_key,
                "model_name": self.model_name,
                "model_type": self.model_type,
                "horizon": int(self.horizon),
                "predicted_return": preds,
                "predicted_direction": directions,
                "predicted_category": pred_cats.astype(int),
                "category_label": cat_labels,
                "category_probabilities": proba_dicts,
            }
        )
        return result

    def predict_from_dataframe(
        self,
        raw_history_df: pd.DataFrame,
        thresholds: Optional[Sequence[float]] = None,
    ) -> pd.DataFrame:
        """Transform raw historical records into features + lags and predict return & category for the latest row of each stock_id."""
        if raw_history_df.empty:
            return self.predict_from_processed_latest(raw_history_df, thresholds=thresholds)

        processed = self.builder.process_dataframe(
            raw_history_df,
            horizon=self.horizon,
            lookback=self.lookback,
            drop_incomplete=True,
            require_target=False,
            validate_input=False,
        )
        if processed.empty:
            return self.predict_from_processed_latest(processed, thresholds=thresholds)

        latest_df = (
            processed.sort_values(["stock_id", "datetime"], ascending=[True, True])
            .groupby("stock_id", as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )
        return self.predict_from_processed_latest(latest_df, thresholds=thresholds)

    def predict_for_stock(
        self,
        stock_id: int,
        loader: Optional[DataLoader] = None,
        lookback_days: int = 120,
        thresholds: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Fetch recent history for a single stock_id from PostgreSQL and return its predicted return and category."""
        own_loader = loader is None
        data_loader = loader or DataLoader(settings=self.settings)
        try:
            raw_df = data_loader.load_latest_stock_history(
                stock_ids=[int(stock_id)],
                lookback_days=max(lookback_days, self.lookback * 3),
            )
            if raw_df.empty:
                raise ValueError(f"No historical data found in PostgreSQL for stock_id={stock_id}")

            pred_df = self.predict_from_dataframe(raw_df, thresholds=thresholds)
            if pred_df.empty:
                raise ValueError(
                    f"Insufficient recent history to compute all lag features for stock_id={stock_id}"
                )

            row = pred_df.iloc[-1]
            return {
                "stock_id": int(row["stock_id"]),
                "datetime": str(row["datetime"]),
                "model_key": str(row["model_key"]),
                "model_name": str(row["model_name"]),
                "model_type": str(row["model_type"]),
                "horizon": int(row["horizon"]),
                "predicted_return": round(float(row["predicted_return"]), 6),
                "predicted_return_pct": f"{float(row['predicted_return']):+.2%}",
                "predicted_direction": str(row["predicted_direction"]),
                "predicted_category": int(row["predicted_category"]),
                "category_label": str(row["category_label"]),
                "category_probabilities": row["category_probabilities"],
            }
        finally:
            if own_loader:
                data_loader.db.close()

    def predict_for_multiple_stocks(
        self,
        stock_ids: Optional[Sequence[int]] = None,
        max_stocks: Optional[int] = 100,
        loader: Optional[DataLoader] = None,
        lookback_days: int = 120,
        thresholds: Optional[Sequence[float]] = None,
    ) -> pd.DataFrame:
        """Predict returns and categories for multiple stocks in memory-controlled chunks (Point 43)."""
        own_loader = loader is None
        data_loader = loader or DataLoader(settings=self.settings)
        try:
            if stock_ids is None:
                stock_ids = data_loader.get_available_stock_ids(
                    start_date="2025-01-01",
                    min_rows=max(self.lookback + 25, 45),
                    limit=max_stocks,
                )

            raw_df = data_loader.load_latest_stock_history(
                stock_ids=stock_ids,
                lookback_days=max(lookback_days, self.lookback * 3),
            )
            return self.predict_from_dataframe(raw_df, thresholds=thresholds)
        finally:
            if own_loader:
                data_loader.db.close()

    def build_stock_ranking(
        self,
        stock_ids: Optional[Sequence[int]] = None,
        max_stocks: Optional[int] = 100,
        loader: Optional[DataLoader] = None,
        thresholds: Optional[Sequence[float]] = None,
    ) -> pd.DataFrame:
        """Create a ranked table of stocks sorted by predicted_return DESC (Point 44)."""
        preds_df = self.predict_for_multiple_stocks(
            stock_ids=stock_ids,
            max_stocks=max_stocks,
            loader=loader,
            thresholds=thresholds,
        )
        if preds_df.empty:
            return preds_df

        ranked = preds_df.sort_values("predicted_return", ascending=False).reset_index(drop=True)
        ranked["predicted_return_pct"] = ranked["predicted_return"].map(lambda x: f"{x:+.2%}")
        return ranked


class MultiModelComparator:
    """Executes predictions using a selected method or compares ALL available methods
    (both regression + derived category and native multi-class classifiers) across multiple horizons
    (by default Day 1 [1d] and Day 2 [2d]).
    If some configured methods do not yet have persisted artifacts on disk, can optionally fit them
    on-the-fly from recent history so every method in the registry is always available for comparison.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        models_dir: Optional[Path] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.models_dir = Path(models_dir or self.settings.models_dir)
        self.builder = DatasetBuilder(self.settings)

    def discover_persisted_models(self, horizon: Optional[int] = None) -> Dict[str, Path]:
        """Return mapping of {model_key: model_dir} for all persisted models matching `horizon` (or fallback flat models)."""
        found: Dict[str, Path] = {}
        if not self.models_dir.exists():
            return found

        if horizon is not None:
            h_dir = self.models_dir / f"horizon_{int(horizon)}d"
            if h_dir.exists():
                for sub in sorted(h_dir.iterdir()):
                    if sub.is_dir() and (sub / "model.joblib").exists():
                        found[sub.name.lower()] = sub

        # Fallback to top-level persisted models if not found in horizon subdir
        for sub in sorted(self.models_dir.iterdir()):
            if sub.is_dir() and not sub.name.startswith("horizon_") and (sub / "model.joblib").exists():
                key = sub.name.lower()
                if key not in found:
                    found[key] = sub
        return found

    def get_all_configured_model_keys(self, include_classifiers: bool = True) -> List[str]:
        keys = list(self.settings.models)
        if include_classifiers:
            keys.extend(self.settings.classification_models)
        return list(dict.fromkeys([k.lower().strip() for k in keys]))

    def _fit_on_the_fly_model(
        self,
        processed_history_df: pd.DataFrame,
        model_key: str,
        horizon: int,
        thresholds: Sequence[float],
    ) -> Tuple[Any, Dict[str, Any], List[str]]:
        """Fit a requested model on-the-fly using historical rows in `processed_history_df` when not yet saved on disk,
        evaluating walk-forward / holdout metrics on the last 20% of sessions.
        """
        eff_t = normalize_thresholds(thresholds)
        df_with_target = self.builder.process_dataframe(
            processed_history_df,
            horizon=horizon,
            lookback=self.settings.features.lookback,
            thresholds=eff_t,
            drop_incomplete=True,
            require_target=True,
            validate_input=False,
        )
        target_col = f"target_{int(horizon)}d"
        feature_cols = get_feature_columns(df_with_target)

        if len(df_with_target) < 10:
            raise ValueError(f"Insufficient history rows ({len(df_with_target)}) to fit {model_key} on the fly.")

        split_idx = max(5, int(len(df_with_target) * 0.8))
        train_part = df_with_target.iloc[:split_idx]
        val_part = df_with_target.iloc[split_idx:]

        X_tr, y_tr = DatasetBuilder.extract_xy(train_part, target_col=target_col, feature_cols=feature_cols)
        pipeline = build_model_pipeline(
            model_key=model_key,
            random_state=self.settings.training.random_seed,
            thresholds=eff_t,
            horizon=horizon,
        )
        pipeline.fit(X_tr, y_tr)

        val_metrics: Dict[str, float] = {}
        if not val_part.empty:
            X_val, y_val = DatasetBuilder.extract_xy(val_part, target_col=target_col, feature_cols=feature_cols)
            y_val_cat = assign_categories(y_val, thresholds=eff_t)
            y_pred, y_pred_cat = extract_pipeline_predictions(pipeline, X_val, thresholds=eff_t)
            val_metrics = compute_metrics(
                y_val,
                y_pred,
                thresholds=eff_t,
                y_true_cat=y_val_cat,
                y_pred_cat=y_pred_cat,
            )

        # Refit on all available labeled rows for the freshest live prediction
        X_all, y_all = DatasetBuilder.extract_xy(df_with_target, target_col=target_col, feature_cols=feature_cols)
        pipeline.fit(X_all, y_all)

        meta = {
            "model": MODEL_DISPLAY_NAMES.get(model_key, model_key),
            "model_key": model_key,
            "model_type": "classification" if is_classification_model(model_key) else "regression",
            "target_horizon": int(horizon),
            "metrics": val_metrics,
            "test_metrics": val_metrics,
            "selection_score": 0.0,
            "rank": 0,
            "fitted_on_the_fly": True,
        }
        return pipeline, meta, feature_cols

    def predict_and_compare_from_dataframe(
        self,
        raw_history_df: pd.DataFrame,
        model_keys: Optional[Sequence[str]] = None,
        horizons: Optional[Sequence[int]] = None,
        thresholds: Optional[Sequence[float]] = None,
        include_metrics: bool = True,
        fit_missing_on_the_fly: bool = True,
        progress_callback: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run one, several, or ALL prediction methods across one or multiple horizons (default [1, 2])
        on `raw_history_df`, returning per-stock predictions, consensus summary, and model leaderboard metrics.
        """
        eff_horizons = [int(h) for h in (horizons if horizons is not None else self.settings.target.default_horizons)]
        if not eff_horizons:
            eff_horizons = [int(self.settings.target.horizon)]
        eff_t = normalize_thresholds(thresholds if thresholds is not None else self.settings.classification.thresholds)
        cat_descriptions = describe_all_categories(eff_t)

        if raw_history_df.empty:
            return {
                "horizons": eff_horizons,
                "thresholds": eff_t,
                "categories": cat_descriptions,
                "stocks": [],
                "leaderboard": {},
            }

        if progress_callback is not None:
            progress_callback(
                8,
                f"Engineering technical, lag, and return features for {raw_history_df['stock_id'].nunique()} stock(s)...",
            )

        # Engineer features once without target removal so the latest row of each stock is preserved
        processed_latest_all = self.builder.process_dataframe(
            raw_history_df,
            horizons=eff_horizons,
            lookback=self.settings.features.lookback,
            thresholds=eff_t,
            drop_incomplete=True,
            require_target=False,
            validate_input=False,
        )
        if processed_latest_all.empty:
            raise ValueError("Insufficient recent history to engineer lag features for target stock(s).")

        latest_df = (
            processed_latest_all.sort_values(["stock_id", "datetime"], ascending=[True, True])
            .groupby("stock_id", as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )

        # Determine which model keys to run
        if model_keys is None or (len(model_keys) == 1 and str(model_keys[0]).lower() == "all"):
            persisted_any: set[str] = set()
            for h in eff_horizons:
                persisted_any.update(self.discover_persisted_models(horizon=h).keys())
            configured_all = self.get_all_configured_model_keys(include_classifiers=True)
            if fit_missing_on_the_fly:
                target_keys = list(dict.fromkeys(configured_all + sorted(persisted_any)))
            else:
                target_keys = sorted(persisted_any) if persisted_any else configured_all
        else:
            target_keys = [k.lower().strip() for k in model_keys]

        per_horizon_preds: Dict[int, List[pd.DataFrame]] = {h: [] for h in eff_horizons}
        leaderboard_by_horizon: Dict[str, List[Dict[str, Any]]] = {}

        total_steps = max(1, len(eff_horizons) * len(target_keys))
        done_steps = 0

        for h in eff_horizons:
            persisted_map = self.discover_persisted_models(horizon=h)
            h_leaderboard: List[Dict[str, Any]] = []

            for m_key in target_keys:
                done_steps += 1
                pct = min(94, 12 + int((done_steps / total_steps) * 80))
                if progress_callback is not None:
                    mode_tag = "persisted" if m_key in persisted_map else "on-the-fly"
                    progress_callback(
                        pct,
                        f"[{done_steps}/{total_steps}] Running method '{MODEL_DISPLAY_NAMES.get(m_key, m_key)}' ({mode_tag}) for horizon {h}d...",
                    )
                try:
                    if m_key in persisted_map:
                        predictor = StockPredictor(
                            model_dir=persisted_map[m_key],
                            model_key=m_key,
                            horizon=h,
                            thresholds=eff_t,
                            settings=self.settings,
                        )
                        pred_df = predictor.predict_from_processed_latest(latest_df, thresholds=eff_t)
                        meta = predictor.metadata
                    elif fit_missing_on_the_fly:
                        pipeline, meta, feat_cols = self._fit_on_the_fly_model(
                            raw_history_df,
                            model_key=m_key,
                            horizon=h,
                            thresholds=eff_t,
                        )
                        X_lat = latest_df[feat_cols].copy()
                        preds, pred_cats = extract_pipeline_predictions(pipeline, X_lat, thresholds=eff_t)
                        proba_dicts: List[Optional[Dict[str, float]]] = [None] * len(X_lat)
                        model_step = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
                        if isinstance(model_step, CategoryClassifierWrapper) and hasattr(pipeline, "predict_proba"):
                            p_mat = np.asarray(pipeline.predict_proba(X_lat), dtype=np.float64)
                            proba_dicts = [
                                {f"category_{c}": round(float(row[c - 1]), 4) for c in range(1, p_mat.shape[1] + 1)}
                                for row in p_mat
                            ]
                        pred_df = pd.DataFrame(
                            {
                                "stock_id": latest_df["stock_id"].astype(int),
                                "datetime": pd.to_datetime(latest_df["datetime"]).dt.strftime("%Y-%m-%d"),
                                "model_key": m_key,
                                "model_name": meta["model"],
                                "model_type": meta["model_type"],
                                "horizon": int(h),
                                "predicted_return": preds.astype(np.float64),
                                "predicted_direction": np.where(preds >= 0.0, "UP", "DOWN"),
                                "predicted_category": pred_cats.astype(int),
                                "category_label": [format_category_label(int(c), thresholds=eff_t) for c in pred_cats],
                                "category_probabilities": proba_dicts,
                            }
                        )
                    else:
                        continue

                    per_horizon_preds[h].append(pred_df)

                    if include_metrics:
                        vm = meta.get("metrics", {})
                        tm = meta.get("test_metrics", {})
                        h_leaderboard.append(
                            {
                                "model_key": m_key,
                                "model_name": meta.get("model", MODEL_DISPLAY_NAMES.get(m_key, m_key)),
                                "model_type": meta.get(
                                    "model_type",
                                    "classification" if is_classification_model(m_key) else "regression",
                                ),
                                "horizon": int(h),
                                "rank": int(meta.get("rank", 0)),
                                "selection_score": round(float(meta.get("selection_score", 0.0)), 5),
                                "val_mae": round(float(vm.get("mae", 0.0)), 5) if vm else None,
                                "val_rmse": round(float(vm.get("rmse", 0.0)), 5) if vm else None,
                                "val_direction_accuracy": round(float(vm.get("direction_accuracy", 0.0)), 5)
                                if vm
                                else None,
                                "val_category_accuracy": round(float(vm.get("category_accuracy", 0.0)), 5)
                                if vm
                                else None,
                                "val_within_1_category_accuracy": round(
                                    float(vm.get("within_1_category_accuracy", 0.0)), 5
                                )
                                if vm
                                else None,
                                "val_macro_f1": round(float(vm.get("macro_f1", 0.0)), 5) if vm else None,
                                "val_cohen_kappa": round(float(vm.get("cohen_kappa", 0.0)), 5) if vm else None,
                                "test_mae": round(float(tm.get("mae", 0.0)), 5) if tm else None,
                                "test_direction_accuracy": round(float(tm.get("direction_accuracy", 0.0)), 5)
                                if tm
                                else None,
                                "test_category_accuracy": round(float(tm.get("category_accuracy", 0.0)), 5)
                                if tm
                                else None,
                                "test_macro_f1": round(float(tm.get("macro_f1", 0.0)), 5) if tm else None,
                            }
                        )
                except Exception as exc:
                    logger.warning("Skipping method '%s' for horizon=%dd: %s", m_key, h, exc)

            h_leaderboard.sort(
                key=lambda x: (
                    x["rank"] if x["rank"] and x["rank"] > 0 else 999,
                    -(x["selection_score"] or 0.0),
                    -(x["val_category_accuracy"] or 0.0),
                )
            )
            leaderboard_by_horizon[f"{h}d"] = h_leaderboard

        # Assemble per-stock side-by-side comparison and consensus across all methods for each horizon
        stocks_payload: List[Dict[str, Any]] = []
        for _, s_row in latest_df.iterrows():
            sid = int(s_row["stock_id"])
            dt_str = pd.to_datetime(s_row["datetime"]).strftime("%Y-%m-%d")
            horizons_summary: Dict[str, Any] = {}

            for h in eff_horizons:
                h_frames = per_horizon_preds.get(h, [])
                if not h_frames:
                    continue
                combined_h = pd.concat(h_frames, ignore_index=True)
                s_preds = combined_h[combined_h["stock_id"] == sid]

                method_items: List[Dict[str, Any]] = []
                reg_returns: List[float] = []
                all_returns: List[float] = []
                all_cats: List[int] = []
                all_dirs: List[str] = []

                lb_lookup = {item["model_key"]: item for item in leaderboard_by_horizon.get(f"{h}d", [])}

                for _, m_row in s_preds.iterrows():
                    mk = str(m_row["model_key"])
                    mtype = str(m_row["model_type"])
                    pret = float(m_row["predicted_return"])
                    pcat = int(m_row["predicted_category"])
                    pdir = str(m_row["predicted_direction"])

                    all_returns.append(pret)
                    if mtype == "regression":
                        reg_returns.append(pret)
                    all_cats.append(pcat)
                    all_dirs.append(pdir)

                    item: Dict[str, Any] = {
                        "model_key": mk,
                        "model_name": str(m_row["model_name"]),
                        "model_type": mtype,
                        "predicted_return": round(pret, 6),
                        "predicted_return_pct": f"{pret:+.2%}",
                        "predicted_direction": pdir,
                        "predicted_category": pcat,
                        "category_label": str(m_row["category_label"]),
                    }
                    if m_row["category_probabilities"] is not None:
                        item["category_probabilities"] = m_row["category_probabilities"]
                    if include_metrics and mk in lb_lookup:
                        lb_info = lb_lookup[mk]
                        item["rank"] = lb_info["rank"]
                        item["val_mae"] = lb_info["val_mae"]
                        item["val_direction_accuracy"] = lb_info["val_direction_accuracy"]
                        item["val_category_accuracy"] = lb_info["val_category_accuracy"]
                        item["val_macro_f1"] = lb_info["val_macro_f1"]
                    method_items.append(item)

                # Sort methods by rank if available
                method_items.sort(key=lambda x: (x.get("rank") or 999, x["model_key"]))

                # Compute consensus across all methods
                cat_counts = Counter(all_cats)
                majority_cat = cat_counts.most_common(1)[0][0] if cat_counts else 3
                dir_counts = Counter(all_dirs)
                majority_dir = dir_counts.most_common(1)[0][0] if dir_counts else "UP"
                mean_ret = float(np.mean(reg_returns if reg_returns else all_returns)) if all_returns else 0.0
                median_ret = float(np.median(reg_returns if reg_returns else all_returns)) if all_returns else 0.0
                mean_ret_cat = int(assign_categories(mean_ret, thresholds=eff_t))

                best_method_pick = method_items[0] if method_items else None

                horizons_summary[f"{h}d"] = {
                    "horizon_days": int(h),
                    "methods_count": len(method_items),
                    "consensus": {
                        "mean_predicted_return": round(mean_ret, 6),
                        "mean_predicted_return_pct": f"{mean_ret:+.2%}",
                        "median_predicted_return": round(median_ret, 6),
                        "median_predicted_return_pct": f"{median_ret:+.2%}",
                        "category_from_mean_return": mean_ret_cat,
                        "category_from_mean_label": format_category_label(mean_ret_cat, thresholds=eff_t),
                        "majority_vote_category": int(majority_cat),
                        "majority_vote_category_label": format_category_label(int(majority_cat), thresholds=eff_t),
                        "category_agreement_ratio": round(cat_counts[majority_cat] / max(len(all_cats), 1), 4),
                        "category_votes": {
                            f"category_{c}": int(cat_counts.get(c, 0)) for c in range(1, len(eff_t) + 2)
                        },
                        "majority_direction": majority_dir,
                        "direction_agreement_ratio": round(dir_counts[majority_dir] / max(len(all_dirs), 1), 4),
                        "direction_votes": {"UP": int(dir_counts.get("UP", 0)), "DOWN": int(dir_counts.get("DOWN", 0))},
                        "best_ranked_model_pick": best_method_pick,
                    },
                    "predictions_by_method": method_items,
                }

            stocks_payload.append(
                {
                    "stock_id": sid,
                    "datetime": dt_str,
                    "horizons": horizons_summary,
                }
            )

        return {
            "horizons": eff_horizons,
            "thresholds": eff_t,
            "categories": {str(k): v for k, v in cat_descriptions.items()},
            "stocks": stocks_payload,
            "leaderboard": leaderboard_by_horizon if include_metrics else {},
        }

    def predict_and_compare_for_stocks(
        self,
        stock_ids: Optional[Sequence[int]] = None,
        max_stocks: int = 20,
        model_keys: Optional[Sequence[str]] = None,
        horizons: Optional[Sequence[int]] = None,
        thresholds: Optional[Sequence[float]] = None,
        include_metrics: bool = True,
        fit_missing_on_the_fly: bool = True,
        loader: Optional[DataLoader] = None,
        lookback_days: int = 180,
        progress_callback: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Load recent history from PostgreSQL for `stock_ids` and execute single-model or all-models comparison."""
        own_loader = loader is None
        data_loader = loader or DataLoader(settings=self.settings)
        try:
            if progress_callback is not None:
                progress_callback(3, f"Loading historical prices and indicators from PostgreSQL for stock_ids={stock_ids}...")
            if stock_ids is None:
                stock_ids = data_loader.get_available_stock_ids(
                    start_date="2025-01-01",
                    min_rows=max(self.settings.features.lookback + 25, 45),
                    limit=max_stocks,
                )
            raw_df = data_loader.load_latest_stock_history(
                stock_ids=[int(s) for s in stock_ids],
                lookback_days=max(lookback_days, self.settings.features.lookback * 4),
            )
            if raw_df.empty:
                raise ValueError(f"No historical data found in PostgreSQL for stock_ids={list(stock_ids)}")

            return self.predict_and_compare_from_dataframe(
                raw_history_df=raw_df,
                model_keys=model_keys,
                horizons=horizons,
                thresholds=thresholds,
                include_metrics=include_metrics,
                fit_missing_on_the_fly=fit_missing_on_the_fly,
                progress_callback=progress_callback,
            )
        finally:
            if own_loader:
                data_loader.db.close()
