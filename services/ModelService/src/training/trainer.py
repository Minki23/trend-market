import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config.settings import Settings, load_settings, logger
from src.dataset.builder import DatasetBuilder, get_feature_columns
from src.features.classification import assign_categories, normalize_thresholds
from src.models.registry import (
    MODEL_DISPLAY_NAMES,
    build_model_pipeline,
    get_model_tuning_candidates,
    is_classification_model,
)
from src.training.evaluation import (
    analyze_by_period,
    analyze_by_stock,
    build_prediction_analysis_table,
    compute_metrics,
)
from src.training.validation import WalkForwardValidator, extract_pipeline_predictions


class ModelTrainer:
    """Orchestrates training, hyperparameter tuning, walk-forward evaluation, model selection, and persistence
    across both regression models (with derived category predictions) and native classification models.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or load_settings()
        self.validator = WalkForwardValidator(self.settings)

    def make_model_factory(
        self,
        model_key: str,
        params: Optional[Dict[str, Any]] = None,
        thresholds: Optional[Sequence[float]] = None,
        horizon: Optional[int] = None,
    ) -> Callable[[], Pipeline]:
        """Return a zero-argument callable that constructs a fresh Pipeline for `model_key`."""
        key = model_key.lower().strip()
        p = dict(params or {})
        if key == "ridge" and "alpha" not in p:
            p["alpha"] = float(self.settings.model.get("alpha", 1.0))

        seed = self.settings.training.random_seed
        eff_t = normalize_thresholds(thresholds or self.settings.classification.thresholds)
        eff_h = int(horizon if horizon is not None else self.settings.target.horizon)

        return lambda: build_model_pipeline(
            model_key=key,
            params=p,
            random_state=seed,
            thresholds=eff_t,
            horizon=eff_h,
        )

    def get_tuning_candidates(self, model_key: str) -> List[Dict[str, Any]]:
        """Return hyperparameter candidates for tuning on validation folds (Point 33)."""
        return get_model_tuning_candidates(model_key, tuning_cfg=self.settings.tuning)

    @staticmethod
    def compute_composite_selection_score(
        mean_metrics: Dict[str, float],
        stability: Dict[str, float],
        baseline_metrics: Optional[Dict[str, float]] = None,
        is_classifier: bool = False,
    ) -> float:
        """Compute multi-criteria selection score combining regression & category classification accuracy."""
        mae = mean_metrics["mae"]
        rmse = mean_metrics["rmse"]
        dir_acc = mean_metrics["direction_accuracy"]
        pearson = mean_metrics["pearson"]
        cat_acc = mean_metrics.get("category_accuracy", 0.2)
        within_1 = mean_metrics.get("within_1_category_accuracy", 0.5)
        macro_f1 = mean_metrics.get("macro_f1", 0.2)
        kappa = mean_metrics.get("cohen_kappa", 0.0)

        base_mae = baseline_metrics["mae"] if baseline_metrics and baseline_metrics["mae"] > 0 else max(mae, 1e-6)
        base_rmse = (
            baseline_metrics["rmse"] if baseline_metrics and baseline_metrics["rmse"] > 0 else max(rmse, 1e-6)
        )

        rel_mae_gain = (base_mae - mae) / base_mae
        rel_rmse_gain = (base_rmse - rmse) / base_rmse

        fold_instability = stability.get("fold_mae_std", 0.0) / base_mae + stability.get(
            "fold_direction_acc_std", 0.0
        )
        period_instability = stability.get("period_direction_acc_std", 0.0)
        stock_dir_median = stability.get("stock_direction_acc_median", dir_acc)

        if is_classifier:
            score = (
                0.25 * (cat_acc - 0.20)
                + 0.20 * (within_1 - 0.50)
                + 0.20 * macro_f1
                + 0.15 * kappa
                + 0.15 * (dir_acc - 0.50)
                + 0.05 * rel_mae_gain
                - 0.05 * (fold_instability + period_instability)
            )
            return float(score)

        score = (
            0.25 * rel_mae_gain
            + 0.20 * rel_rmse_gain
            + 0.20 * (dir_acc - 0.50)
            + 0.10 * pearson
            + 0.10 * (cat_acc - 0.20)
            + 0.05 * kappa
            + 0.10 * (stock_dir_median - 0.50)
            - 0.10 * (fold_instability + period_instability)
        )
        if abs(pearson) < 1e-6 and abs(mean_metrics.get("spearman", 0.0)) < 1e-6:
            score -= 0.15
        return float(score)

    def tune_and_validate_model(
        self,
        df: Union[pd.DataFrame, Path],
        model_key: str,
        target_col: str = "target_2d",
        feature_cols: Optional[Sequence[str]] = None,
        training_years: Optional[int] = None,
        tune_hyperparameters: bool = True,
        baseline_metrics: Optional[Dict[str, float]] = None,
        thresholds: Optional[Sequence[float]] = None,
        horizon: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Tune hyperparameters on walk-forward validation folds (loading each fold once) and return best result."""
        t0 = time.perf_counter()
        key = model_key.lower().strip()
        display_name = MODEL_DISPLAY_NAMES.get(key, model_key)
        is_clf = is_classification_model(key)
        eff_t = normalize_thresholds(thresholds or self.settings.classification.thresholds)
        logger.info("Training & validating %s (%s)...", display_name, "classifier" if is_clf else "regressor")

        candidates = self.get_tuning_candidates(key) if tune_hyperparameters else [{}]
        cand_factories = [
            (p, self.make_model_factory(key, p, thresholds=eff_t, horizon=horizon)) for p in candidates
        ]

        evaluated = self.validator.evaluate_candidates_walk_forward(
            data_source=df,
            candidate_factories=cand_factories,
            target_col=target_col,
            feature_cols=feature_cols,
            training_years=training_years,
            thresholds=eff_t,
        )

        best_result: Optional[Dict[str, Any]] = None
        best_params: Dict[str, Any] = {}
        best_score = -float("inf")

        for params, wf_res in evaluated:
            score = self.compute_composite_selection_score(
                wf_res["mean_metrics"],  # type: ignore[arg-type]
                wf_res["stability"],  # type: ignore[arg-type]
                baseline_metrics=baseline_metrics,
                is_classifier=is_clf,
            )
            if best_result is None or score > best_score:
                best_score = score
                best_result = wf_res
                best_params = params

        assert best_result is not None
        elapsed = time.perf_counter() - t0
        m = best_result["mean_metrics"]
        logger.info(
            "Model: %s (type=%s, params=%s, time=%.2fs) | MAE: %.4f | RMSE: %.4f | DirAcc: %.1f%% | CatAcc: %.1f%% | F1: %.3f | Kappa: %.3f",
            display_name,
            "classification" if is_clf else "regression",
            best_params,
            elapsed,
            m["mae"],
            m["rmse"],
            m["direction_accuracy"] * 100.0,
            m.get("category_accuracy", 0.0) * 100.0,
            m.get("macro_f1", 0.0),
            m.get("cohen_kappa", 0.0),
        )

        return {
            "model_key": key,
            "model_name": display_name,
            "model_type": "classification" if is_clf else "regression",
            "best_params": best_params,
            "selection_score": best_score,
            "training_time_sec": elapsed,
            **best_result,
        }

    def run_model_comparison_and_selection(
        self,
        df: Union[pd.DataFrame, Path],
        model_keys: Optional[Sequence[str]] = None,
        classification_model_keys: Optional[Sequence[str]] = None,
        include_classification_models: bool = False,
        target_col: Optional[str] = None,
        horizon: Optional[int] = None,
        feature_cols: Optional[Sequence[str]] = None,
        training_years: Optional[int] = None,
        tune_hyperparameters: bool = True,
        thresholds: Optional[Sequence[float]] = None,
        save_all_models: bool = False,
        output_dir: Optional[Path] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
        """Evaluate baseline, regression, and (optionally) native classification models via walk-forward validation,
        select the best model, evaluate on the held-out test set, and optionally persist all trained models.
        """
        eff_horizon = int(horizon if horizon is not None else self.settings.target.horizon)
        if target_col is not None:
            eff_target = target_col
            if eff_target.startswith("target_") and eff_target.endswith("d"):
                try:
                    eff_horizon = int(eff_target[len("target_") : -1])
                except ValueError:
                    pass
        else:
            eff_target = f"target_{eff_horizon}d"

        eff_years = training_years if training_years is not None else self.settings.training.years
        eff_t = normalize_thresholds(thresholds or self.settings.classification.thresholds)

        if feature_cols is not None:
            cols = list(feature_cols)
        elif isinstance(df, pd.DataFrame):
            cols = get_feature_columns(df)
        else:
            cols = get_feature_columns(pd.read_parquet(df).head(1))

        reg_keys = list(model_keys if model_keys is not None else self.settings.models)
        clf_keys = (
            list(
                classification_model_keys
                if classification_model_keys is not None
                else self.settings.classification_models
            )
            if include_classification_models
            else []
        )
        combined_keys = list(dict.fromkeys(reg_keys + clf_keys))

        baseline_res = self.tune_and_validate_model(
            df=df,
            model_key="dummy",
            target_col=eff_target,
            feature_cols=cols,
            training_years=eff_years,
            tune_hyperparameters=False,
            thresholds=eff_t,
            horizon=eff_horizon,
        )
        baseline_metrics = baseline_res["mean_metrics"]

        all_results: List[Dict[str, Any]] = [baseline_res]
        ml_candidates: List[Dict[str, Any]] = []

        for key in combined_keys:
            if key.lower() in ("dummy", "baseline", "zero_baseline"):
                continue
            res = self.tune_and_validate_model(
                df=df,
                model_key=key,
                target_col=eff_target,
                feature_cols=cols,
                training_years=eff_years,
                tune_hyperparameters=tune_hyperparameters,
                baseline_metrics=baseline_metrics,
                thresholds=eff_t,
                horizon=eff_horizon,
            )
            all_results.append(res)
            ml_candidates.append(res)

        if not ml_candidates:
            ml_candidates = [baseline_res]

        ml_candidates.sort(key=lambda r: r["selection_score"], reverse=True)
        for rank_idx, cand in enumerate(ml_candidates, start=1):
            cand["rank"] = rank_idx
        baseline_res["rank"] = len(ml_candidates) + 1

        best_candidate = ml_candidates[0]
        logger.info(
            "Selected best model for horizon=%dd: %s (selection_score=%.4f, params=%s)",
            eff_horizon,
            best_candidate["model_name"],
            best_candidate["selection_score"],
            best_candidate["best_params"],
        )

        final_eval = self.fit_final_and_evaluate_test(
            df=df,
            model_key=best_candidate["model_key"],
            params=best_candidate["best_params"],
            target_col=eff_target,
            feature_cols=cols,
            training_years=eff_years,
            thresholds=eff_t,
            horizon=eff_horizon,
        )
        best_candidate["test_metrics"] = final_eval["test_metrics"]

        if save_all_models:
            for cand in all_results:
                m_key = cand["model_key"]
                if m_key == best_candidate["model_key"]:
                    cand_eval = final_eval
                else:
                    cand_eval = self.fit_final_and_evaluate_test(
                        df=df,
                        model_key=m_key,
                        params=cand["best_params"],
                        target_col=eff_target,
                        feature_cols=cols,
                        training_years=eff_years,
                        thresholds=eff_t,
                        horizon=eff_horizon,
                    )
                    cand["test_metrics"] = cand_eval["test_metrics"]

                self.save_model(
                    pipeline=cand_eval["pipeline"],
                    model_key=m_key,
                    model_name=cand["model_name"],
                    params=cand["best_params"],
                    feature_cols=cols,
                    training_start=cand_eval["training_start"],
                    training_end=cand_eval["training_end"],
                    validation_metrics=cand["mean_metrics"],
                    test_metrics=cand_eval["test_metrics"],
                    fold_metrics=cand["fold_metrics"],
                    stability=cand["stability"],
                    target_horizon=eff_horizon,
                    lookback=self.settings.features.lookback,
                    training_years=eff_years,
                    thresholds=eff_t,
                    selection_score=cand["selection_score"],
                    rank=cand.get("rank", 0),
                    output_dir=output_dir,
                )

        return best_candidate, all_results, final_eval

    def fit_final_and_evaluate_test(
        self,
        df: Union[pd.DataFrame, Path],
        model_key: str,
        params: Dict[str, Any],
        target_col: str,
        feature_cols: Sequence[str],
        training_years: Optional[int] = None,
        thresholds: Optional[Sequence[float]] = None,
        horizon: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Fit the chosen model on the pre-test training window and evaluate once on the held-out test set."""
        eff_t = normalize_thresholds(thresholds or self.settings.classification.thresholds)
        folds = self.validator.build_folds(df, training_years=training_years, include_test_fold=True)
        test_folds = [f for f in folds if f.is_test]
        needed_cols = list(dict.fromkeys(["stock_id", "datetime", target_col] + list(feature_cols)))

        if test_folds:
            test_fold = test_folds[-1]
            train_df, test_df = self.validator.slice_fold(df, test_fold, columns=needed_cols)
        else:
            if isinstance(df, (str, Path)):
                full_df = pd.read_parquet(df, columns=needed_cols)
            else:
                full_df = df
            train_df = full_df.iloc[: int(len(full_df) * 0.85)].reset_index(drop=True)
            test_df = full_df.iloc[int(len(full_df) * 0.85) :].reset_index(drop=True)

        X_train, y_train = DatasetBuilder.extract_xy(train_df, target_col=target_col, feature_cols=feature_cols)
        factory = self.make_model_factory(model_key, params, thresholds=eff_t, horizon=horizon)
        pipeline = factory()
        pipeline.fit(X_train, y_train)

        training_start = train_df["datetime"].min().strftime("%Y-%m-%d")
        training_end = train_df["datetime"].max().strftime("%Y-%m-%d")
        training_samples = len(train_df)
        del train_df, X_train, y_train
        gc.collect()

        test_metrics: Dict[str, float] = {}
        pred_table = pd.DataFrame()
        stock_report = pd.DataFrame()
        period_report = pd.DataFrame()

        if not test_df.empty:
            X_test, y_test = DatasetBuilder.extract_xy(test_df, target_col=target_col, feature_cols=feature_cols)
            y_test_cat = assign_categories(y_test, thresholds=eff_t)
            y_pred, y_pred_cat = extract_pipeline_predictions(pipeline, X_test, thresholds=eff_t)
            test_metrics = compute_metrics(
                y_test,
                y_pred,
                thresholds=eff_t,
                y_true_cat=y_test_cat,
                y_pred_cat=y_pred_cat,
            )
            pred_table = build_prediction_analysis_table(
                test_df,
                y_test,
                y_pred,
                thresholds=eff_t,
                y_true_cat=y_test_cat,
                y_pred_cat=y_pred_cat,
            )
            stock_report = analyze_by_stock(pred_table)
            period_report = analyze_by_period(pred_table)
            logger.info(
                "Final Test Set [%s] (%s..%s, %s samples) | MAE: %.4f | RMSE: %.4f | DirAcc: %.1f%% | CatAcc: %.1f%% | F1: %.3f",
                model_key,
                test_df["datetime"].min().strftime("%Y-%m-%d"),
                test_df["datetime"].max().strftime("%Y-%m-%d"),
                f"{len(test_df):,}",
                test_metrics["mae"],
                test_metrics["rmse"],
                test_metrics["direction_accuracy"] * 100.0,
                test_metrics.get("category_accuracy", 0.0) * 100.0,
                test_metrics.get("macro_f1", 0.0),
            )

        return {
            "pipeline": pipeline,
            "training_start": training_start,
            "training_end": training_end,
            "training_samples": training_samples,
            "test_metrics": test_metrics,
            "test_prediction_table": pred_table,
            "test_stock_report": stock_report,
            "test_period_report": period_report,
        }

    def _write_model_bundle(
        self,
        pipeline: Pipeline,
        metadata: Dict[str, Any],
        model_dir: Path,
    ) -> Tuple[Path, Path]:
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "model.joblib"
        metadata_path = model_dir / "metadata.json"

        try:
            if model_path.exists():
                model_path.unlink()
            joblib.dump(pipeline, model_path)
        except PermissionError:
            alt_path = model_dir / f"model_{int(time.time())}.joblib"
            joblib.dump(pipeline, alt_path)
            try:
                alt_path.replace(model_path)
            except PermissionError:
                model_path = alt_path

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

        return model_path, metadata_path

    def save_model(
        self,
        pipeline: Pipeline,
        model_key: str,
        model_name: str,
        params: Dict[str, Any],
        feature_cols: Sequence[str],
        training_start: str,
        training_end: str,
        validation_metrics: Dict[str, float],
        test_metrics: Optional[Dict[str, float]] = None,
        fold_metrics: Optional[List[Dict[str, Any]]] = None,
        stability: Optional[Dict[str, float]] = None,
        target_horizon: Optional[int] = None,
        lookback: Optional[int] = None,
        training_years: Optional[int] = None,
        thresholds: Optional[Sequence[float]] = None,
        selection_score: Optional[float] = None,
        rank: Optional[int] = None,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Path]:
        """Save trained Pipeline to both `models/horizon_{h}d/{model_key}/` and (if default horizon or single horizon)
        `models/{model_key}/` with full validation, test, and category classification metadata.
        """
        eff_horizon = int(target_horizon if target_horizon is not None else self.settings.target.horizon)
        eff_lookback = int(lookback if lookback is not None else self.settings.features.lookback)
        eff_years = int(training_years if training_years is not None else self.settings.training.years)
        eff_t = normalize_thresholds(thresholds or self.settings.classification.thresholds)
        key = model_key.lower().strip()
        is_clf = is_classification_model(key)

        base_models_dir = Path(output_dir or self.settings.models_dir)

        metadata = {
            "model": model_name,
            "model_key": key,
            "model_type": "classification" if is_clf else "regression",
            "model_version": "2.0.0",
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "random_seed": self.settings.training.random_seed,
            "model_parameters": params,
            "target": f"target_{eff_horizon}d",
            "target_horizon": eff_horizon,
            "classification_thresholds": eff_t,
            "lookback": eff_lookback,
            "training_years": eff_years,
            "training_start": training_start,
            "training_end": training_end,
            "selection_score": float(selection_score) if selection_score is not None else 0.0,
            "rank": int(rank) if rank is not None else 0,
            "features": list(feature_cols),
            "metrics": validation_metrics,
            "test_metrics": test_metrics or {},
            "fold_metrics": fold_metrics or [],
            "stability": stability or {},
        }

        # Always save under horizon-specific folder: models/horizon_{h}d/{model_key}
        horizon_dir = base_models_dir / f"horizon_{eff_horizon}d" / key
        h_model_path, h_meta_path = self._write_model_bundle(pipeline, metadata, horizon_dir)

        # Also save under top-level models/{model_key} when saving the default horizon (or if none exists yet)
        flat_dir = base_models_dir / key
        if eff_horizon == self.settings.target.horizon or not (flat_dir / "model.joblib").exists():
            model_path, metadata_path = self._write_model_bundle(pipeline, metadata, flat_dir)
        else:
            model_path, metadata_path = h_model_path, h_meta_path

        logger.info("Model [%s, %dd] saved to %s", key, eff_horizon, h_model_path)
        return {
            "model_path": model_path,
            "metadata_path": metadata_path,
            "horizon_model_path": h_model_path,
            "horizon_metadata_path": h_meta_path,
        }

    def build_leaderboard_dataframe(
        self,
        all_results: Sequence[Dict[str, Any]],
        horizon: int,
    ) -> pd.DataFrame:
        """Build a clean leaderboard table comparing all evaluated methods on validation & test metrics."""
        rows: List[Dict[str, Any]] = []
        for res in all_results:
            vm = res.get("mean_metrics", {})
            tm = res.get("test_metrics", {})
            rows.append(
                {
                    "rank": int(res.get("rank", 999)),
                    "model_key": res["model_key"],
                    "model_name": res["model_name"],
                    "model_type": res.get("model_type", "regression"),
                    "horizon": int(horizon),
                    "selection_score": round(float(res.get("selection_score", 0.0)), 5),
                    "val_mae": round(float(vm.get("mae", 0.0)), 5),
                    "val_rmse": round(float(vm.get("rmse", 0.0)), 5),
                    "val_r2": round(float(vm.get("r2", 0.0)), 5),
                    "val_direction_accuracy": round(float(vm.get("direction_accuracy", 0.0)), 5),
                    "val_category_accuracy": round(float(vm.get("category_accuracy", 0.0)), 5),
                    "val_within_1_cat_acc": round(float(vm.get("within_1_category_accuracy", 0.0)), 5),
                    "val_macro_f1": round(float(vm.get("macro_f1", 0.0)), 5),
                    "val_cohen_kappa": round(float(vm.get("cohen_kappa", 0.0)), 5),
                    "val_pearson": round(float(vm.get("pearson", 0.0)), 5),
                    "val_spearman": round(float(vm.get("spearman", 0.0)), 5),
                    "test_mae": round(float(tm.get("mae", 0.0)), 5) if tm else None,
                    "test_direction_accuracy": round(float(tm.get("direction_accuracy", 0.0)), 5) if tm else None,
                    "test_category_accuracy": round(float(tm.get("category_accuracy", 0.0)), 5) if tm else None,
                    "test_macro_f1": round(float(tm.get("macro_f1", 0.0)), 5) if tm else None,
                }
            )
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values(["rank", "selection_score"], ascending=[True, False]).reset_index(drop=True)
        return df

    def run_experiments_grid(
        self,
        raw_df: pd.DataFrame,
        horizons: Sequence[int] = (1, 2, 3, 5, 7, 10),
        lookbacks: Sequence[int] = (5, 10, 20, 30, 60),
        training_periods: Sequence[int] = (1, 2, 3, 5),
        models: Sequence[str] = ("linear_regression", "ridge", "elastic_net", "xgboost", "lightgbm"),
        save_path: Optional[Path] = None,
    ) -> pd.DataFrame:
        """Run systematic experiments across horizons, lookbacks, training periods, and models (Point 55)."""
        builder = DatasetBuilder(self.settings)
        records: List[Dict[str, Any]] = []

        for h in horizons:
            for lb in lookbacks:
                proc_df = builder.process_dataframe(
                    raw_df,
                    horizon=h,
                    lookback=lb,
                    drop_incomplete=True,
                    require_target=True,
                    validate_input=True,
                )
                if proc_df.empty:
                    continue
                target_col = f"target_{h}d"
                feat_cols = get_feature_columns(proc_df)

                for tp in training_periods:
                    for m_key in models:
                        factory = self.make_model_factory(m_key, horizon=h)
                        wf = self.validator.evaluate_model_walk_forward(
                            df=proc_df,
                            model_builder_fn=factory,
                            target_col=target_col,
                            feature_cols=feat_cols,
                            training_years=tp,
                        )
                        mm = wf["mean_metrics"]
                        records.append(
                            {
                                "model": MODEL_DISPLAY_NAMES.get(m_key.lower(), m_key),
                                "horizon": int(h),
                                "lookback": int(lb),
                                "training_period": f"{tp}y",
                                "MAE": mm["mae"],
                                "RMSE": mm["rmse"],
                                "R2": mm["r2"],
                                "direction_accuracy": mm["direction_accuracy"],
                                "category_accuracy": mm.get("category_accuracy", 0.0),
                                "macro_f1": mm.get("macro_f1", 0.0),
                                "pearson": mm["pearson"],
                                "spearman": mm["spearman"],
                            }
                        )

        exp_df = pd.DataFrame(records)
        out_file = save_path or (self.settings.experiments_dir / "experiments_results.csv")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        exp_df.to_csv(out_file, index=False)
        logger.info("Saved %d experiment results to %s", len(exp_df), out_file)
        return exp_df
