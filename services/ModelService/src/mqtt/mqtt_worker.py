import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import pandas as pd
import yaml

from src.config.settings import DEFAULT_CONFIG_PATH, Settings, load_settings, logger
from src.data.loader import DataLoader
from src.data.xtb_universe import (
    enrich_company_name_from_xtb,
    get_xtb_tradable_tickers_list,
    load_xtb_tradable_universe,
)
from src.features.classification import describe_all_categories, normalize_thresholds
from src.prediction.allocator import build_diversified_investment_plan
from src.prediction.predictor import MultiModelComparator, StockPredictor

try:
    import paho.mqtt.client as mqtt  # type: ignore[import-untyped]

    HAS_PAHO_MQTT = True
except ImportError:
    mqtt = None  # type: ignore[assignment]
    HAS_PAHO_MQTT = False


def _create_paho_client() -> Any:
    if not HAS_PAHO_MQTT or mqtt is None:
        raise RuntimeError("paho-mqtt is not installed. Run `pip install paho-mqtt`.")
    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
    return mqtt.Client()


class ModelMqttWorker:
    """MQTT service worker for ModelService.
    Subscribes to:
      - `model/predict`: predict for a stock or list of stocks using a chosen method (or `"model": "all"`)
      - `model/compare`: run ALL prediction methods (regression + classification) and return comparison + consensus + metrics
      - `model/config`: inspect or dynamically change category thresholds (e.g. [-0.05, -0.02, 0.02, 0.05]) & default horizons
      - `model/train`: trigger model training and evaluation across all methods for specified horizons
    Publishes structured JSON responses to `model/result` (or `payload["reply_topic"]`).
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        models_dir: Optional[Path] = None,
        loader: Optional[DataLoader] = None,
        raw_df_provider: Optional[Callable[[Optional[Sequence[int]]], pd.DataFrame]] = None,
        train_callback: Optional[Callable[..., Dict[str, Any]]] = None,
        publish_callback: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.models_dir = Path(models_dir or self.settings.models_dir)
        self.loader = loader
        self.raw_df_provider = raw_df_provider
        self.train_callback = train_callback
        self._publish_callback = publish_callback
        self._client: Any = None
        self._publish_lock = threading.Lock()
        self._worker_pool = threading.Semaphore(2)
        self.comparator = MultiModelComparator(settings=self.settings, models_dir=self.models_dir)

    @property
    def subscribe_topics(self) -> List[str]:
        topics_map = self.settings.mqtt.subscribe_topics
        return list(
            dict.fromkeys(
                [
                    topics_map.get("predict", "model/predict"),
                    topics_map.get("compare", "model/compare"),
                    topics_map.get("train", "model/train"),
                    topics_map.get("config", "model/config"),
                ]
            )
        )

    def _parse_payload(self, payload: Union[str, bytes, Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return dict(payload)
        if isinstance(payload, bytes):
            text = payload.decode("utf-8").strip()
        else:
            text = str(payload).strip()
        if not text:
            return {}
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("MQTT JSON payload must be a JSON object.")
        return data

    def _resolve_stock_ids(self, req: Dict[str, Any]) -> Optional[List[int]]:
        resolved: List[int] = []
        if "stock_ids" in req and req["stock_ids"] is not None:
            if isinstance(req["stock_ids"], (list, tuple)):
                resolved.extend(int(x) for x in req["stock_ids"])
            else:
                resolved.append(int(req["stock_ids"]))
        elif "stock_id" in req and req["stock_id"] is not None:
            resolved.append(int(req["stock_id"]))

        if not resolved:
            tickers: List[str] = []
            if "tickers" in req and req["tickers"]:
                if isinstance(req["tickers"], (list, tuple)):
                    tickers.extend(str(t).strip() for t in req["tickers"] if str(t).strip())
                else:
                    tickers.append(str(req["tickers"]).strip())
            elif "ticker" in req and req["ticker"]:
                tickers.append(str(req["ticker"]).strip())

            if tickers:
                from sqlalchemy import text as sql_text

                own_l = self.loader is None
                ldr = self.loader or DataLoader(settings=self.settings)
                try:
                    with ldr.db.connection() as conn:
                        rows = conn.execute(
                            sql_text("SELECT stock_id FROM stocks WHERE ticker = ANY(:tickers) ORDER BY stock_id ASC"),
                            {"tickers": tickers},
                        ).fetchall()
                    resolved = [int(r[0]) for r in rows]
                finally:
                    if own_l:
                        ldr.db.close()

        return resolved if resolved else None

    def _resolve_horizons(self, req: Dict[str, Any]) -> List[int]:
        if "horizons" in req and req["horizons"] is not None:
            if isinstance(req["horizons"], (list, tuple)):
                return [int(h) for h in req["horizons"]]
            return [int(req["horizons"])]
        if "horizon" in req and req["horizon"] is not None:
            return [int(req["horizon"])]
        return list(self.settings.target.default_horizons or [1, 2])

    def _resolve_thresholds(self, req: Dict[str, Any]) -> List[float]:
        if "thresholds" in req and req["thresholds"] is not None:
            return normalize_thresholds(req["thresholds"])
        return list(self.settings.classification.thresholds)

    def _handle_config(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if "thresholds" in req and req["thresholds"] is not None:
            custom_labels = req.get("labels")
            parsed_labels = {int(k): str(v) for k, v in custom_labels.items()} if isinstance(custom_labels, dict) else None
            self.settings.classification.update_thresholds(req["thresholds"], custom_labels=parsed_labels)

        if "horizon" in req and req["horizon"] is not None:
            h = int(req["horizon"])
            self.settings.target.horizon = h
            self.settings.training.target_horizon = h

        if "horizons" in req and req["horizons"] is not None:
            hs = [int(x) for x in req["horizons"]]
            self.settings.target.default_horizons = hs

        if "default_model" in req and req["default_model"]:
            self.settings.model["type"] = str(req["default_model"]).lower().strip()

        if req.get("persist", False) and DEFAULT_CONFIG_PATH.exists():
            try:
                with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg_data = yaml.safe_load(f) or {}
                cfg_data.setdefault("target", {})["horizon"] = self.settings.target.horizon
                cfg_data["target"]["default_horizons"] = self.settings.target.default_horizons
                cfg_data.setdefault("classification", {})["thresholds"] = self.settings.classification.thresholds
                cfg_data["classification"]["labels"] = self.settings.classification.labels
                cfg_data.setdefault("model", {})["type"] = self.settings.model.get("type", "ridge")
                with open(DEFAULT_CONFIG_PATH, "w", encoding="utf-8") as f:
                    yaml.safe_dump(cfg_data, f, sort_keys=False)
            except Exception as exc:
                logger.warning("Could not persist updated config to %s: %s", DEFAULT_CONFIG_PATH, exc)

        # Discover available processed Parquet dataframes and metadata
        out_dir = self.settings.data.processed_dir
        available_dataframes: List[Dict[str, Any]] = [
            {
                "key": "database_full",
                "label": "PostgreSQL — Whole Dataset (All Stocks)",
                "type": "database",
            },
            {
                "key": "database_subset",
                "label": "PostgreSQL — Filtered Subset (Max Stocks / Selected Tickers / Date Range)",
                "type": "database",
            },
        ]
        for pq_name, pq_label in [
            ("dataset.parquet", "Cached Parquet — Full Engineered Dataset (dataset.parquet)"),
            ("train.parquet", "Cached Parquet — Training Split (train.parquet)"),
            ("validation.parquet", "Cached Parquet — Validation Split (validation.parquet)"),
            ("test.parquet", "Cached Parquet — Test Split (test.parquet)"),
        ]:
            pq_path = out_dir / pq_name
            exists = pq_path.exists()
            size_mb = round(pq_path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
            available_dataframes.append(
                {
                    "key": pq_name,
                    "label": f"{pq_label}{' [' + str(size_mb) + ' MB]' if exists else ' [not built yet]'}",
                    "type": "parquet",
                    "exists": exists,
                    "size_mb": size_mb,
                }
            )

        available_stocks_with_data: List[Dict[str, Any]] = []
        xtb_stocks_count = 0
        all_db_stocks_count = 0
        if self.raw_df_provider is None:
            try:
                from sqlalchemy import text as sql_text

                own_l = self.loader is None
                ldr = self.loader or DataLoader(settings=self.settings)
                try:
                    price_tbl = ldr.schema_info["price_table"]
                    xtb_universe = load_xtb_tradable_universe(exclude_close_only=True)
                    with ldr.db.connection() as conn:
                        s_rows = conn.execute(
                            sql_text(
                                f"""
                                SELECT s.stock_id, s.ticker, COALESCE(s.short_name, s.long_name, s.ticker) AS name, COUNT(*) AS rows_cnt
                                FROM {price_tbl} p
                                JOIN stocks s ON s.stock_id = p.stock_id
                                GROUP BY s.stock_id, s.ticker, s.short_name, s.long_name
                                HAVING COUNT(*) >= 35
                                ORDER BY s.ticker ASC
                                """
                            )
                        ).fetchall()
                    for r in s_rows:
                        t_str = str(r[1])
                        xtb_meta = xtb_universe.get(t_str.upper())
                        is_xtb = xtb_meta is not None
                        if is_xtb:
                            xtb_stocks_count += 1
                        all_db_stocks_count += 1
                        available_stocks_with_data.append(
                            {
                                "stock_id": int(r[0]),
                                "ticker": t_str,
                                "is_xtb": is_xtb,
                                "xtb_symbol": xtb_meta.get("xtb_symbol", t_str) if xtb_meta else None,
                                "name": enrich_company_name_from_xtb(t_str, str(r[2])),
                                "rows": int(r[3]),
                            }
                        )
                finally:
                    if own_l:
                        ldr.db.close()
            except Exception:
                pass

        return {
            "action": "config",
            "default_model": self.settings.model.get("type", "ridge"),
            "default_horizon": self.settings.target.horizon,
            "default_horizons": self.settings.target.default_horizons,
            "allowed_horizons": self.settings.target.allowed_horizons,
            "xtb_stocks_count": xtb_stocks_count,
            "all_db_stocks_count": all_db_stocks_count,
            "available_stocks": available_stocks_with_data,
            "data_frame_defaults": {
                "start_date": self.settings.data.start_date or "2019-01-01",
                "end_date": self.settings.data.end_date,
                "train_end": self.settings.training.train_end,
                "val_end": self.settings.training.val_end,
                "training_years": self.settings.training.years,
                "max_stocks": self.settings.data.max_stocks,
            },
            "available_dataframes": available_dataframes,
            "classification": {
                "enabled": self.settings.classification.enabled,
                "num_categories": self.settings.classification.num_categories,
                "thresholds": self.settings.classification.thresholds,
                "categories": {str(k): v for k, v in self.settings.classification.labels.items()},
            },
            "available_regression_models": self.settings.models,
            "available_classification_models": self.settings.classification_models,
        }

    def _emit_progress(
        self,
        request_id: str,
        action: str,
        percent: int,
        message: str,
        status: str = "running",
    ) -> None:
        prog_topic = getattr(self.settings.mqtt, "progress_topic", "model/progress")
        event = {
            "request_id": request_id,
            "action": action,
            "status": status,
            "percent": int(max(0, min(100, percent))),
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self.publish_json(prog_topic, event)
        except Exception:
            pass

    def _handle_compare(self, req: Dict[str, Any], force_all: bool = True, req_id: str = "req") -> Dict[str, Any]:
        stock_ids = self._resolve_stock_ids(req)
        horizons = self._resolve_horizons(req)
        thresholds = self._resolve_thresholds(req)
        include_metrics = bool(req.get("include_metrics", True))
        raw_max_stocks = req.get("max_stocks")
        max_stocks: Optional[int] = (
            int(raw_max_stocks) if (raw_max_stocks is not None and int(raw_max_stocks) > 0) else None
        )

        model_param = req.get("models") or req.get("model") or req.get("model_key")
        if force_all or model_param is None:
            model_keys: Optional[List[str]] = ["all"]
        elif isinstance(model_param, (list, tuple)):
            model_keys = [str(m).lower().strip() for m in model_param]
        else:
            m_str = str(model_param).lower().strip()
            model_keys = ["all"] if m_str in ("all", "*", "compare") else [m_str]

        action_name = "compare" if (model_keys == ["all"] or len(model_keys or []) > 1) else "predict"
        xtb_only = bool(req["xtb_only"]) if req.get("xtb_only") is not None else True
        prog_cb = lambda pct, msg: self._emit_progress(req_id, action_name, pct, msg)

        if self.raw_df_provider is not None:
            raw_df = self.raw_df_provider(stock_ids)
            comparison = self.comparator.predict_and_compare_from_dataframe(
                raw_history_df=raw_df,
                model_keys=model_keys,
                horizons=horizons,
                thresholds=thresholds,
                include_metrics=include_metrics,
                fit_missing_on_the_fly=bool(req.get("fit_missing_on_the_fly", True)),
                progress_callback=prog_cb,
                xtb_only=xtb_only,
            )
        else:
            comparison = self.comparator.predict_and_compare_for_stocks(
                stock_ids=stock_ids,
                max_stocks=max_stocks,
                model_keys=model_keys,
                horizons=horizons,
                thresholds=thresholds,
                include_metrics=include_metrics,
                fit_missing_on_the_fly=bool(req.get("fit_missing_on_the_fly", True)),
                loader=self.loader,
                progress_callback=prog_cb,
                xtb_only=xtb_only,
            )

        selected_model_for_alloc = (
            model_keys[0] if (model_keys and len(model_keys) == 1 and model_keys[0] != "all") else None
        )
        investment_plan = build_diversified_investment_plan(
            stocks_payload=comparison.get("stocks", []),
            budget=float(req.get("budget") or 10000.0),
            top_k=int(req.get("top_k") or 5),
            max_allocation_pct=float(req.get("max_allocation_pct") or 25.0),
            allocation_mode=str(req.get("allocation_mode") or "weighted"),
            ranking_horizon=str(req.get("ranking_horizon") or "combined_1d_2d"),
            selected_model=selected_model_for_alloc,
            min_predicted_return_pct=float(
                req["min_predicted_return_pct"] if req.get("min_predicted_return_pct") is not None else 0.5
            ),
            min_predicted_category=int(
                req["min_predicted_category"] if req.get("min_predicted_category") is not None else 3
            ),
            round_whole_shares=bool(
                req["round_whole_shares"] if req.get("round_whole_shares") is not None else True
            ),
            filter_unprofitable_after_fees=bool(
                req["filter_unprofitable_after_fees"]
                if req.get("filter_unprofitable_after_fees") is not None
                else True
            ),
            preset=str(req.get("preset") or "gpw_standard"),
            commission_pct=float(req["commission_pct"]) if req.get("commission_pct") is not None else None,
            min_commission=float(req["min_commission"]) if req.get("min_commission") is not None else None,
            slippage_pct=float(req["slippage_pct"]) if req.get("slippage_pct") is not None else None,
            fx_fee_pct=float(req["fx_fee_pct"]) if req.get("fx_fee_pct") is not None else None,
            fixed_fee_per_trade=float(req["fixed_fee_per_trade"])
            if req.get("fixed_fee_per_trade") is not None
            else None,
            tax_rate_pct=float(req["tax_rate_pct"]) if req.get("tax_rate_pct") is not None else None,
        )

        return {
            "action": action_name,
            "xtb_only": xtb_only,
            "requested_models": model_keys,
            **comparison,
            "investment_plan": investment_plan,
        }

    def _handle_predict(self, req: Dict[str, Any], req_id: str = "req") -> Dict[str, Any]:
        model_param = req.get("models") or req.get("model") or req.get("model_key")
        # If user requests model="all" or multiple models on model/predict, run full comparison
        if isinstance(model_param, (list, tuple)) or (
            isinstance(model_param, str) and model_param.lower().strip() in ("all", "*", "compare")
        ):
            return self._handle_compare(req, force_all=False, req_id=req_id)

        chosen_model = (
            str(model_param).lower().strip()
            if model_param
            else str(self.settings.model.get("type", "ridge")).lower().strip()
        )
        req_with_model = {**req, "model": chosen_model}
        res = self._handle_compare(req_with_model, force_all=False, req_id=req_id)
        res["action"] = "predict"
        res["selected_model"] = chosen_model
        return res

    def _handle_train(self, req: Dict[str, Any], req_id: str = "req") -> Dict[str, Any]:
        horizons = self._resolve_horizons(req)
        thresholds = self._resolve_thresholds(req)
        stock_ids = self._resolve_stock_ids(req)
        raw_max_stocks = req.get("max_stocks", self.settings.data.max_stocks)
        max_stocks = int(raw_max_stocks) if (raw_max_stocks is not None and int(raw_max_stocks) > 0) else None
        dataset_source = str(req.get("dataset_source") or "database_full").strip()
        if dataset_source == "database_full":
            max_stocks = None
            stock_ids = None

        start_date = req.get("start_date")
        end_date = req.get("end_date")
        train_start = req.get("train_start")
        train_end = req.get("train_end")
        val_start = req.get("val_start")
        val_end = req.get("val_end")
        test_start = req.get("test_start")
        test_end = req.get("test_end")
        training_years = int(req["training_years"]) if req.get("training_years") is not None else None
        tune = bool(req.get("tune", True))
        reuse_parquet = bool(req.get("reuse_parquet", False)) or dataset_source.endswith(".parquet")
        include_classifiers = bool(req.get("include_classification_models", True))

        self.settings.classification.update_thresholds(thresholds)
        self._emit_progress(
            req_id,
            "train",
            5,
            f"Starting training (source={dataset_source}, max_stocks={max_stocks or 'ALL'}, horizons={horizons})...",
        )

        if self.train_callback is not None:
            train_res = self.train_callback(
                horizons=horizons,
                thresholds=thresholds,
                max_stocks=max_stocks,
                stock_ids=stock_ids,
                dataset_source=dataset_source,
                start_date=start_date,
                end_date=end_date,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
                training_years=training_years,
                tune=tune,
                reuse_parquet=reuse_parquet,
                include_classification_models=include_classifiers,
            )
            return {
                "action": "train",
                "dataset_source": dataset_source,
                "max_stocks": max_stocks,
                "horizons": horizons,
                "thresholds": thresholds,
                **train_res,
            }

        from src.main import run_training_pipeline

        summary_by_horizon: Dict[str, Any] = {}
        for idx, h in enumerate(horizons, start=1):
            pct_start = 10 + int(((idx - 1) / max(1, len(horizons))) * 80)
            self._emit_progress(req_id, "train", pct_start, f"Training & validating all models for horizon {h}d ({idx}/{len(horizons)})...")
            out = run_training_pipeline(
                max_stocks=max_stocks,
                stock_ids=stock_ids,
                start_date=start_date,
                end_date=end_date,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
                dataset_source=dataset_source,
                training_years=training_years,
                horizon=int(h),
                tune=tune,
                reuse_parquet=reuse_parquet or (idx > 1),
                thresholds=thresholds,
                include_classification_models=include_classifiers,
                save_all_models=True,
                progress_callback=lambda p, m: self._emit_progress(req_id, "train", p, m),
            )
            best = out["best_candidate"]
            lb_df: pd.DataFrame = out["leaderboard"]
            summary_by_horizon[f"{h}d"] = {
                "best_model_key": best["model_key"],
                "best_model_name": best["model_name"],
                "best_selection_score": round(float(best["selection_score"]), 5),
                "models_evaluated": len(out["all_results"]),
                "leaderboard": lb_df.to_dict(orient="records") if not lb_df.empty else [],
            }
            pct_end = 10 + int((idx / max(1, len(horizons))) * 85)
            self._emit_progress(
                req_id,
                "train",
                pct_end,
                f"Completed horizon {h}d: best model is {best['model_name']} ({len(out['all_results'])} methods evaluated).",
            )

        return {
            "action": "train",
            "dataset_source": dataset_source,
            "max_stocks": max_stocks,
            "horizons": horizons,
            "thresholds": thresholds,
            "categories": {str(k): v for k, v in describe_all_categories(thresholds).items()},
            "results_by_horizon": summary_by_horizon,
        }

    def handle_message(
        self,
        topic: str,
        payload: Union[str, bytes, Dict[str, Any]],
        publish: bool = True,
    ) -> Dict[str, Any]:
        """Process an incoming MQTT message on `topic`, publish JSON response to `reply_topic` (or `model/result`),
        and return the response dictionary.
        """
        t0 = time.perf_counter()
        req_id = f"req-{uuid.uuid4().hex[:8]}"
        reply_topic = self.settings.mqtt.publish_topic

        try:
            req = self._parse_payload(payload)
            req_id = str(req.get("request_id", req_id))
            reply_topic = str(req.get("reply_topic", self.settings.mqtt.publish_topic))

            sub_map = self.settings.mqtt.subscribe_topics
            action = str(req.get("action", "")).lower().strip()

            self._emit_progress(req_id, action or topic, 2, f"Received MQTT request on '{topic}' (request_id={req_id})")

            if topic == sub_map.get("config", "model/config") or action == "config":
                body = self._handle_config(req)
            elif topic == sub_map.get("compare", "model/compare") or action == "compare":
                body = self._handle_compare(req, force_all=False, req_id=req_id)
            elif topic == sub_map.get("train", "model/train") or action == "train":
                body = self._handle_train(req, req_id=req_id)
            elif topic == sub_map.get("predict", "model/predict") or action in ("predict", ""):
                body = self._handle_predict(req, req_id=req_id)
            else:
                raise ValueError(f"Unsupported MQTT topic '{topic}' or action '{action}'.")

            elapsed = round(time.perf_counter() - t0, 4)
            self._emit_progress(
                req_id,
                str(body.get("action", action or topic)),
                100,
                f"Finished '{body.get('action', topic)}' in {elapsed:.2f}s. Publishing result to '{reply_topic}'.",
                status="completed",
            )

            response: Dict[str, Any] = {
                "request_id": req_id,
                "status": "ok",
                "topic": topic,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_sec": elapsed,
                **body,
            }
        except Exception as exc:
            logger.exception("Error handling MQTT message on topic '%s'", topic)
            elapsed = round(time.perf_counter() - t0, 4)
            self._emit_progress(
                req_id,
                topic,
                100,
                f"Error on '{topic}': {exc}",
                status="error",
            )
            response = {
                "request_id": req_id,
                "status": "error",
                "topic": topic,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_sec": elapsed,
                "error": str(exc),
            }

        if publish:
            self.publish_json(reply_topic, response)
        return response

    def publish_json(self, topic: str, data: Dict[str, Any]) -> None:
        payload_str = json.dumps(data, ensure_ascii=False)
        if self._publish_callback is not None:
            self._publish_callback(topic, payload_str)
            return
        if self._client is not None:
            with self._publish_lock:
                self._client.publish(topic, payload_str, qos=1)

    def _on_connect(self, client: Any, userdata: Any, flags: Any, rc: int) -> None:
        logger.info("Connected to MQTT broker %s:%d (rc=%d)", self.settings.mqtt.host, self.settings.mqtt.port, rc)
        for t in self.subscribe_topics:
            client.subscribe(t, qos=1)
            logger.info("Subscribed to MQTT topic: %s", t)

    def _process_message_bg(self, topic: str, payload: bytes) -> None:
        with self._worker_pool:
            self.handle_message(topic, payload, publish=True)

    def _on_message(self, client: Any, userdata: Any, msg: Any) -> None:
        logger.info("Received MQTT message on topic '%s' (%d bytes)", msg.topic, len(msg.payload))
        t = threading.Thread(
            target=self._process_message_bg,
            args=(msg.topic, bytes(msg.payload)),
            daemon=True,
        )
        t.start()

    def run_forever(self) -> None:
        """Connect to the Mosquitto broker and run the blocking MQTT event loop."""
        client = _create_paho_client()
        self._client = client
        client.on_connect = self._on_connect
        client.on_message = self._on_message

        logger.info(
            "Starting ModelService MQTT worker connecting to %s:%d...",
            self.settings.mqtt.host,
            self.settings.mqtt.port,
        )
        client.connect(self.settings.mqtt.host, self.settings.mqtt.port, keepalive=60)
        client.loop_forever()


def send_mqtt_request_and_wait(
    topic: str,
    payload: Union[str, Dict[str, Any]],
    host: str = "localhost",
    port: int = 1883,
    reply_topic: Optional[str] = None,
    timeout_sec: float = 30.0,
) -> Dict[str, Any]:
    """Helper utility to publish a request to `topic` (e.g. `model/predict` or `model/compare`)
    and wait for the matching response on `reply_topic` (`model/result`).
    """
    client = _create_paho_client()
    data = json.loads(payload) if isinstance(payload, str) else dict(payload)
    req_id = str(data.get("request_id") or f"cli-{uuid.uuid4().hex[:8]}")
    data["request_id"] = req_id
    eff_reply_topic = str(reply_topic or data.get("reply_topic") or "model/result")
    data["reply_topic"] = eff_reply_topic

    received: Dict[str, Any] = {}
    done_event = threading.Event()

    def on_connect(c: Any, userdata: Any, flags: Any, rc: int) -> None:
        c.subscribe(eff_reply_topic, qos=1)

    def on_message(c: Any, userdata: Any, msg: Any) -> None:
        try:
            resp = json.loads(msg.payload.decode("utf-8"))
            if isinstance(resp, dict) and resp.get("request_id") == req_id:
                received.update(resp)
                done_event.set()
        except Exception:
            pass

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(host, port, keepalive=60)
    client.loop_start()
    try:
        time.sleep(0.2)
        pub_info = client.publish(topic, json.dumps(data), qos=1)
        pub_info.wait_for_publish(timeout=5.0)
        if not done_event.wait(timeout=timeout_sec):
            raise TimeoutError(
                f"Timed out after {timeout_sec}s waiting for MQTT reply on '{eff_reply_topic}' (request_id={req_id})."
            )
        return received
    finally:
        client.loop_stop()
        client.disconnect()
