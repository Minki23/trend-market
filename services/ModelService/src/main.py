import argparse
import json
from typing import Any, Dict, List, Optional, Sequence

from src.config.settings import load_settings, logger
from src.data.database import DatabaseManager
from src.data.loader import DataLoader
from src.dataset.builder import DatasetBuilder
from src.features.classification import normalize_thresholds
from src.mqtt.mqtt_worker import ModelMqttWorker, send_mqtt_request_and_wait
from src.prediction.predictor import MultiModelComparator, StockPredictor
from src.training.trainer import ModelTrainer


def run_training_pipeline(
    max_stocks: Optional[int] = None,
    stock_ids: Optional[Sequence[int]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    train_start: Optional[str] = None,
    train_end: Optional[str] = None,
    val_start: Optional[str] = None,
    val_end: Optional[str] = None,
    test_start: Optional[str] = None,
    test_end: Optional[str] = None,
    dataset_source: Optional[str] = None,
    horizon: Optional[int] = None,
    horizons: Optional[Sequence[int]] = None,
    lookback: Optional[int] = None,
    training_years: Optional[int] = None,
    tune: bool = True,
    reuse_parquet: bool = False,
    thresholds: Optional[Sequence[float]] = None,
    include_classification_models: bool = True,
    save_all_models: bool = True,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute the complete Stock Prediction ML Pipeline end-to-end with bounded memory
    for the target horizon (default 2d) or multiple horizons (e.g. [1, 2]).
    Supports training on the entire PostgreSQL dataset (`max_stocks=None`), a selected list of stocks,
    a specific existing Parquet dataframe (`dataset.parquet`, `train.parquet`, `validation.parquet`, `test.parquet`),
    or custom train/validation/test date boundaries.
    """
    settings = load_settings()
    if max_stocks is not None:
        settings.data.max_stocks = int(max_stocks) if int(max_stocks) > 0 else None
    if start_date:
        settings.data.start_date = str(start_date)
    if end_date:
        settings.data.end_date = str(end_date)
    if train_end:
        settings.training.train_end = str(train_end)
    if val_end:
        settings.training.val_end = str(val_end)
    if any(x is not None for x in (train_start, train_end, val_start, val_end, test_start, test_end)):
        t_start = str(train_start or start_date or settings.data.start_date or "2019-01-01")
        t_end = str(train_end or settings.training.train_end or "2024-12-31")
        v_end = str(val_end or t_end)
        v_start = str(val_start or t_start)
        tst_start = str(test_start or v_end)
        tst_end = str(test_end or end_date or "2026-12-31")
        settings.validation.folds = [
            {
                "name": "Custom_Fold",
                "train_start": t_start,
                "train_end": t_end,
                "val_start": v_start,
                "val_end": v_end,
            }
        ]
        settings.validation.test_period = {
            "train_start": t_start,
            "train_end": v_end,
            "test_start": tst_start,
            "test_end": tst_end,
        }

    if horizon is not None:
        settings.target.horizon = int(horizon)
        settings.training.target_horizon = int(horizon)
    if horizons is not None:
        eff_horizons = [int(h) for h in horizons]
    elif horizon is not None:
        eff_horizons = [int(horizon)]
    else:
        eff_horizons = sorted(set(settings.target.default_horizons) | {settings.target.horizon})

    if lookback is not None:
        settings.features.lookback = lookback
        settings.training.lookback = lookback
    if training_years is not None:
        settings.training.years = training_years
        settings.training.training_years = training_years
    if thresholds is not None:
        settings.classification.update_thresholds(thresholds)

    eff_t = normalize_thresholds(settings.classification.thresholds)

    out_dir = settings.data.processed_dir
    parquet_paths = {
        "dataset": out_dir / "dataset.parquet",
        "train": out_dir / "train.parquet",
        "validation": out_dir / "validation.parquet",
        "test": out_dir / "test.parquet",
    }

    chosen_source_key = (dataset_source or "database_full").lower().strip()
    if chosen_source_key in ("parquet", "dataset.parquet", "dataset_parquet", "reuse_parquet"):
        reuse_parquet = True
        dataset_parquet_path = parquet_paths["dataset"]
    elif chosen_source_key in ("train.parquet", "train_parquet"):
        reuse_parquet = True
        dataset_parquet_path = parquet_paths["train"]
    elif chosen_source_key in ("validation.parquet", "validation_parquet"):
        reuse_parquet = True
        dataset_parquet_path = parquet_paths["validation"]
    elif chosen_source_key in ("test.parquet", "test_parquet"):
        reuse_parquet = True
        dataset_parquet_path = parquet_paths["test"]
    else:
        dataset_parquet_path = parquet_paths["dataset"]

    if reuse_parquet and dataset_parquet_path.exists():
        import pandas as pd
        from src.dataset.builder import get_feature_columns

        logger.info("Using existing Parquet dataframe at %s", dataset_parquet_path)
        if progress_callback:
            progress_callback(12, f"Reusing existing Parquet dataframe: {dataset_parquet_path.name}")
        sample_df = pd.read_parquet(dataset_parquet_path).head(1)
        feature_cols = get_feature_columns(sample_df)
    else:
        if progress_callback:
            scope_desc = (
                f"{len(stock_ids)} selected stocks"
                if stock_ids
                else (f"top {settings.data.max_stocks} stocks" if settings.data.max_stocks else "WHOLE PostgreSQL dataset (all stocks)")
            )
            progress_callback(8, f"Streaming & building feature dataset from {scope_desc} ({settings.data.start_date}..{settings.data.end_date or 'latest'})...")
        db = DatabaseManager(settings.database)
        try:
            db.check_and_ensure_indexes(create_if_missing=True)
            loader = DataLoader(db_manager=db, settings=settings)
            builder = DatasetBuilder(settings=settings)

            stream_info = builder.build_and_stream_to_parquet(
                loader=loader,
                stock_ids=stock_ids,
                start_date=settings.data.start_date,
                end_date=settings.data.end_date,
                max_stocks=settings.data.max_stocks,
                horizon=settings.target.horizon,
                horizons=eff_horizons,
                lookback=settings.features.lookback,
                thresholds=eff_t,
            )
            parquet_paths = stream_info["paths"]  # type: ignore[assignment]
            feature_cols = stream_info["feature_cols"]  # type: ignore[assignment]
            dataset_parquet_path = parquet_paths["dataset"]
        finally:
            db.close()

    trainer = ModelTrainer(settings=settings)
    exp_dir = settings.experiments_dir
    exp_dir.mkdir(parents=True, exist_ok=True)

    primary_result: Optional[Dict[str, Any]] = None
    results_by_horizon: Dict[int, Dict[str, Any]] = {}

    for h in eff_horizons:
        target_col = f"target_{h}d"
        best_candidate, all_results, final_eval = trainer.run_model_comparison_and_selection(
            df=dataset_parquet_path,
            target_col=target_col,
            horizon=h,
            feature_cols=feature_cols,
            training_years=settings.training.years,
            tune_hyperparameters=tune,
            thresholds=eff_t,
            include_classification_models=include_classification_models,
            save_all_models=save_all_models,
        )

        saved_paths = trainer.save_model(
            pipeline=final_eval["pipeline"],
            model_key=best_candidate["model_key"],
            model_name=best_candidate["model_name"],
            params=best_candidate["best_params"],
            feature_cols=feature_cols,
            training_start=final_eval["training_start"],
            training_end=final_eval["training_end"],
            validation_metrics=best_candidate["mean_metrics"],
            test_metrics=final_eval["test_metrics"],
            fold_metrics=best_candidate["fold_metrics"],
            stability=best_candidate["stability"],
            target_horizon=h,
            lookback=settings.features.lookback,
            training_years=settings.training.years,
            thresholds=eff_t,
            selection_score=best_candidate["selection_score"],
            rank=best_candidate.get("rank", 1),
        )

        leaderboard_df = trainer.build_leaderboard_dataframe(all_results, horizon=h)
        leaderboard_df.to_csv(exp_dir / f"model_comparison_{h}d.csv", index=False)
        with open(exp_dir / f"model_comparison_{h}d.json", "w", encoding="utf-8") as f:
            json.dump(leaderboard_df.to_dict(orient="records"), f, indent=2)

        if not final_eval["test_prediction_table"].empty:
            final_eval["test_prediction_table"].to_parquet(
                exp_dir / f"test_predictions_{h}d.parquet", index=False
            )
            if h == settings.target.horizon:
                final_eval["test_prediction_table"].to_parquet(
                    exp_dir / "test_predictions.parquet", index=False
                )
                final_eval["test_stock_report"].to_csv(exp_dir / "stock_analysis_report.csv", index=False)
                final_eval["test_period_report"].to_csv(exp_dir / "period_analysis_report.csv", index=False)

        if h == settings.target.horizon:
            best_candidate["period_report"].to_csv(
                exp_dir / "validation_period_analysis_report.csv", index=False
            )
            best_candidate["stock_report"].to_csv(
                exp_dir / "validation_stock_analysis_report.csv", index=False
            )

        h_bundle = {
            "horizon": h,
            "best_candidate": best_candidate,
            "all_results": all_results,
            "final_eval": final_eval,
            "leaderboard": leaderboard_df,
            "parquet_paths": parquet_paths,
            "saved_paths": saved_paths,
        }
        results_by_horizon[h] = h_bundle
        if h == settings.target.horizon or primary_result is None:
            primary_result = h_bundle

    assert primary_result is not None
    primary_result["results_by_horizon"] = results_by_horizon
    return primary_result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock Prediction ML Pipeline & MQTT Service CLI")
    subparsers = parser.add_subparsers(dest="command", required=False)

    train_p = subparsers.add_parser("train", help="Run full training and walk-forward validation pipeline")
    train_p.add_argument("--max-stocks", type=int, default=None, help="Limit number of stocks loaded")
    train_p.add_argument("--horizon", type=int, default=None, help="Primary target horizon in sessions (default: 2)")
    train_p.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=None,
        help="Target horizons in sessions to train (e.g. --horizons 1 2)",
    )
    train_p.add_argument("--lookback", type=int, default=None, help="Feature lookback sessions")
    train_p.add_argument("--training-years", type=int, default=None, help="Training window in years (1,2,3,5)")
    train_p.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Return category thresholds (e.g. -0.05 -0.02 0.02 0.05 or -5 -2 2 5)",
    )
    train_p.add_argument("--no-tune", action="store_true", help="Disable hyperparameter grid tuning")
    train_p.add_argument("--reuse-parquet", action="store_true", help="Reuse existing data/processed/dataset.parquet")

    pred_p = subparsers.add_parser("predict", help="Predict future return and category for a single stock_id")
    pred_p.add_argument("--stock-id", type=int, required=True, help="Target stock_id")
    pred_p.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model key (e.g. ridge, xgboost, logistic_regression, or 'all' to compare all methods)",
    )
    pred_p.add_argument("--horizons", type=int, nargs="+", default=None, help="Horizons to predict (default: 1 2)")
    pred_p.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Optional category thresholds override (e.g. -0.05 -0.02 0.02 0.05)",
    )

    cmp_p = subparsers.add_parser("compare", help="Run ALL prediction methods and compare results & accuracy")
    cmp_p.add_argument("--stock-id", type=int, nargs="+", required=True, help="Target stock_id(s)")
    cmp_p.add_argument("--horizons", type=int, nargs="+", default=None, help="Horizons to compare (default: 1 2)")
    cmp_p.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Optional category thresholds override (e.g. -0.05 -0.02 0.02 0.05)",
    )

    rank_p = subparsers.add_parser("rank", help="Predict and rank multiple stocks")
    rank_p.add_argument("--max-stocks", type=int, default=50, help="Number of stocks to rank")
    rank_p.add_argument("--top", type=int, default=15, help="Display top N stocks")
    rank_p.add_argument("--model", type=str, default=None, help="Optional model key")
    rank_p.add_argument("--horizon", type=int, default=None, help="Optional horizon (default: 2)")
    rank_p.add_argument("--thresholds", type=float, nargs="+", default=None, help="Category thresholds override")

    exp_p = subparsers.add_parser("experiments", help="Run multi-configuration experiment grid")
    exp_p.add_argument("--max-stocks", type=int, default=30, help="Number of stocks for experiment grid")

    mqtt_p = subparsers.add_parser("mqtt", help="Run Mosquitto MQTT worker for ModelService")
    mqtt_p.add_argument("--host", type=str, default=None, help="MQTT broker host (default from config/env)")
    mqtt_p.add_argument("--port", type=int, default=None, help="MQTT broker port (default: 1883)")

    send_p = subparsers.add_parser("mqtt-send", help="Publish an MQTT message to ModelService and wait for reply")
    send_p.add_argument(
        "--topic",
        type=str,
        default="model/predict",
        help="MQTT topic (model/predict, model/compare, model/config, model/train)",
    )
    send_p.add_argument("--payload", type=str, required=True, help="JSON payload string")
    send_p.add_argument("--host", type=str, default=None, help="MQTT broker host")
    send_p.add_argument("--port", type=int, default=None, help="MQTT broker port")
    send_p.add_argument("--timeout", type=float, default=60.0, help="Reply timeout in seconds")

    serve_p = subparsers.add_parser("serve", help="Run FastAPI prediction server")
    serve_p.add_argument("--host", type=str, default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    cmd = args.command or "train"

    if cmd == "train":
        run_training_pipeline(
            max_stocks=getattr(args, "max_stocks", None),
            horizon=getattr(args, "horizon", None),
            horizons=getattr(args, "horizons", None),
            lookback=getattr(args, "lookback", None),
            training_years=getattr(args, "training_years", None),
            thresholds=getattr(args, "thresholds", None),
            tune=not getattr(args, "no_tune", False),
            reuse_parquet=getattr(args, "reuse_parquet", False),
        )
    elif cmd == "predict":
        if args.model and args.model.lower().strip() in ("all", "*", "compare"):
            comparator = MultiModelComparator()
            comp_res = comparator.predict_and_compare_for_stocks(
                stock_ids=[args.stock_id],
                model_keys=["all"],
                horizons=args.horizons,
                thresholds=args.thresholds,
            )
            print(json.dumps(comp_res, indent=2))
        else:
            settings = load_settings()
            horizons = args.horizons or settings.target.default_horizons
            for h in horizons:
                predictor = StockPredictor(model_key=args.model, horizon=h, thresholds=args.thresholds)
                result = predictor.predict_for_stock(stock_id=args.stock_id, thresholds=args.thresholds)
                logger.info(
                    "Prediction [%s] for stock_id=%d (date=%s, horizon=%dd): %+.4f (%s) | Dir=%s | Category=%s",
                    result["model_name"],
                    result["stock_id"],
                    result["datetime"],
                    result["horizon"],
                    result["predicted_return"],
                    result["predicted_return_pct"],
                    result["predicted_direction"],
                    result["category_label"],
                )
    elif cmd == "compare":
        comparator = MultiModelComparator()
        comp_res = comparator.predict_and_compare_for_stocks(
            stock_ids=args.stock_id,
            model_keys=["all"],
            horizons=args.horizons,
            thresholds=args.thresholds,
        )
        print(json.dumps(comp_res, indent=2))
    elif cmd == "rank":
        predictor = StockPredictor(model_key=args.model, horizon=args.horizon, thresholds=args.thresholds)
        ranking_df = predictor.build_stock_ranking(max_stocks=args.max_stocks, thresholds=args.thresholds)
        print(ranking_df.head(args.top).to_string(index=False))
    elif cmd == "experiments":
        settings = load_settings()
        loader = DataLoader(settings=settings)
        try:
            raw_df = loader.load_data(max_stocks=args.max_stocks)
            trainer = ModelTrainer(settings=settings)
            exp_df = trainer.run_experiments_grid(raw_df=raw_df)
            print(exp_df.head(20).to_string(index=False))
        finally:
            loader.db.close()
    elif cmd == "mqtt":
        settings = load_settings()
        if args.host:
            settings.mqtt.host = args.host
        if args.port:
            settings.mqtt.port = args.port
        worker = ModelMqttWorker(settings=settings)
        worker.run_forever()
    elif cmd == "mqtt-send":
        settings = load_settings()
        host = args.host or settings.mqtt.host
        port = args.port or settings.mqtt.port
        resp = send_mqtt_request_and_wait(
            topic=args.topic,
            payload=args.payload,
            host=host,
            port=port,
            timeout_sec=args.timeout,
        )
        print(json.dumps(resp, indent=2))
    elif cmd == "serve":
        import uvicorn

        uvicorn.run("src.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
