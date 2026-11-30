import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import pandas as pd
from sqlalchemy import text as sql_text

from src.config.settings import (
    Settings,
    describe_all_categories,
    load_settings,
    logger,
    normalize_thresholds,
)
from src.simulation.engine import MarketSimulator
from src.simulation.models_support import SimulationDataLoader
from src.simulation.tax_engine import DeductionConfig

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


class SimulationMqttWorker:
    """MQTT service worker for SimulationService.
    Subscribes to:
      - `simulation/run`: run historical trading & tax simulation for a chosen prediction method (or `"model": "all"`)
      - `simulation/compare`: run and compare ALL 29 prediction methods + Buy & Hold Benchmark with taxes & broker fees
      - `simulation/config`: inspect or update tax presets, default simulation parameters, and available stocks
    Publishes structured JSON responses to `simulation/result` and progress telemetry to `simulation/progress`.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        models_dir: Optional[Path] = None,
        loader: Optional[SimulationDataLoader] = None,
        raw_df_provider: Optional[Callable[[Optional[Sequence[int]]], pd.DataFrame]] = None,
        publish_callback: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.models_dir = Path(models_dir or self.settings.models_dir)
        self.loader = loader
        self.raw_df_provider = raw_df_provider
        self._publish_callback = publish_callback
        self._client: Any = None
        self._publish_lock = threading.Lock()
        self._worker_pool = threading.Semaphore(2)
        self.simulator = MarketSimulator(settings=self.settings, models_dir=self.models_dir)

    @property
    def subscribe_topics(self) -> List[str]:
        t_map = self.settings.mqtt.subscribe_topics
        return list(
            dict.fromkeys(
                [
                    t_map.get("run", "simulation/run"),
                    t_map.get("compare", "simulation/compare"),
                    t_map.get("config", "simulation/config"),
                ]
            )
        )

    def _parse_payload(self, payload: Union[str, bytes, Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return dict(payload)
        text = payload.decode("utf-8").strip() if isinstance(payload, bytes) else str(payload).strip()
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
                resolved.extend(int(x) for x in req["stock_ids"] if str(x).strip())
            elif str(req["stock_ids"]).strip():
                resolved.append(int(req["stock_ids"]))
        elif "stock_id" in req and req["stock_id"] is not None and str(req["stock_id"]).strip():
            resolved.append(int(req["stock_id"]))

        if not resolved:
            tickers: List[str] = []
            if "tickers" in req and req["tickers"]:
                if isinstance(req["tickers"], (list, tuple)):
                    tickers.extend(str(t).strip() for t in req["tickers"] if str(t).strip())
                else:
                    tickers.extend(str(t).strip() for t in str(req["tickers"]).split(",") if str(t).strip())
            elif "ticker" in req and req["ticker"] and str(req["ticker"]).strip():
                tickers.append(str(req["ticker"]).strip())

            if tickers and self.raw_df_provider is None:
                own_l = self.loader is None
                ldr = self.loader or SimulationDataLoader(settings=self.settings)
                try:
                    with ldr.connection() as conn:
                        rows = conn.execute(
                            sql_text("SELECT stock_id FROM stocks WHERE ticker = ANY(:tickers) ORDER BY stock_id ASC"),
                            {"tickers": tickers},
                        ).fetchall()
                    resolved = [int(r[0]) for r in rows]
                finally:
                    if own_l:
                        ldr.close()

        return resolved if resolved else None

    def _emit_progress(
        self,
        request_id: str,
        action: str,
        percent: int,
        message: str,
        status: str = "running",
        partial_simulation: Optional[Dict[str, Any]] = None,
    ) -> None:
        prog_topic = getattr(self.settings.mqtt, "progress_topic", "simulation/progress")
        event: Dict[str, Any] = {
            "request_id": request_id,
            "action": action,
            "status": status,
            "percent": int(max(0, min(100, percent))),
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if partial_simulation is not None:
            event["partial_simulation"] = partial_simulation
        try:
            self.publish_json(prog_topic, event)
        except Exception:
            pass

    def _handle_config(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if "thresholds" in req and req["thresholds"] is not None:
            self.settings.thresholds = normalize_thresholds(req["thresholds"])

        avail_stocks: List[Dict[str, Any]] = []
        if self.raw_df_provider is None:
            own_l = self.loader is None
            ldr = self.loader or SimulationDataLoader(settings=self.settings)
            try:
                avail_stocks = ldr.get_available_stocks(min_rows=45)
            except Exception:
                pass
            finally:
                if own_l:
                    ldr.close()

        return {
            "action": "config",
            "simulation_defaults": {
                "initial_capital": self.settings.simulation.initial_capital,
                "default_horizon": self.settings.simulation.default_horizon,
                "allowed_horizons": self.settings.simulation.allowed_horizons,
                "default_mode": self.settings.simulation.default_mode,
                "default_allocation_mode": self.settings.simulation.default_allocation_mode,
                "default_max_allocation_pct": self.settings.simulation.default_max_allocation_pct,
                "default_ranking_horizon": self.settings.simulation.default_ranking_horizon,
                "default_round_whole_shares": self.settings.simulation.default_round_whole_shares,
                "default_filter_unprofitable_after_fees": self.settings.simulation.default_filter_unprofitable_after_fees,
                "default_top_k": self.settings.simulation.default_top_k,
                "default_simulation_days": self.settings.simulation.default_simulation_days,
                "min_predicted_return_pct": self.settings.simulation.min_predicted_return_pct,
                "min_predicted_category": self.settings.simulation.min_predicted_category,
                "default_preset": self.settings.simulation.default_preset,
            },
            "tax_presets": list(self.settings.tax_presets.values()),
            "thresholds": self.settings.thresholds,
            "categories": {str(k): v for k, v in describe_all_categories(self.settings.thresholds).items()},
            "available_stocks": avail_stocks,
            "available_regression_models": self.settings.models,
            "available_classification_models": self.settings.classification_models,
        }

    def _handle_simulation(self, req: Dict[str, Any], force_all: bool = False, req_id: str = "sim") -> Dict[str, Any]:
        stock_ids = self._resolve_stock_ids(req)
        raw_max_stocks = req.get("max_stocks")
        max_stocks = int(raw_max_stocks) if (raw_max_stocks is not None and str(raw_max_stocks).strip() != "" and int(raw_max_stocks) > 0) else None

        horizon = int(req.get("horizon") or (req["horizons"][0] if isinstance(req.get("horizons"), list) and req["horizons"] else self.settings.simulation.default_horizon))
        initial_capital = float(req.get("initial_capital") or self.settings.simulation.initial_capital)
        simulation_mode = str(req.get("simulation_mode") or self.settings.simulation.default_mode).lower().strip()
        if simulation_mode not in ("portfolio", "per_stock"):
            simulation_mode = "portfolio"
        allocation_mode = str(req.get("allocation_mode") or self.settings.simulation.default_allocation_mode).lower().strip()
        max_allocation_pct = float(req["max_allocation_pct"]) if req.get("max_allocation_pct") is not None else self.settings.simulation.default_max_allocation_pct
        ranking_horizon = str(req.get("ranking_horizon") or self.settings.simulation.default_ranking_horizon).lower().strip()
        round_whole_shares = bool(req["round_whole_shares"]) if req.get("round_whole_shares") is not None else self.settings.simulation.default_round_whole_shares
        filter_unprofitable = (
            bool(req["filter_unprofitable_after_fees"])
            if req.get("filter_unprofitable_after_fees") is not None
            else self.settings.simulation.default_filter_unprofitable_after_fees
        )
        top_k = int(req.get("top_k") or self.settings.simulation.default_top_k)
        simulation_days = int(req.get("simulation_days") or self.settings.simulation.default_simulation_days)
        sim_start_date = req.get("sim_start_date") or None
        sim_end_date = req.get("sim_end_date") or None

        min_ret_pct = float(req["min_predicted_return_pct"]) if req.get("min_predicted_return_pct") is not None else self.settings.simulation.min_predicted_return_pct
        min_cat = int(req["min_predicted_category"]) if req.get("min_predicted_category") is not None else 1
        stop_loss = float(req["stop_loss_pct"]) if (req.get("stop_loss_pct") is not None and float(req["stop_loss_pct"]) > 0) else None
        take_profit = float(req["take_profit_pct"]) if (req.get("take_profit_pct") is not None and float(req["take_profit_pct"]) > 0) else None
        allow_short = bool(req["allow_short"]) if req.get("allow_short") is not None else False

        thresholds = normalize_thresholds(req.get("thresholds") or self.settings.thresholds)
        ded_cfg = DeductionConfig.from_request(req, presets=self.settings.tax_presets)

        model_param = req.get("models") or req.get("model") or req.get("model_key")
        if force_all or model_param is None:
            model_keys: List[str] = ["all"]
        elif isinstance(model_param, (list, tuple)):
            model_keys = [str(m).lower().strip() for m in model_param]
        else:
            m_str = str(model_param).lower().strip()
            model_keys = ["all"] if m_str in ("all", "*", "compare") else [m_str]

        action_name = "compare" if (model_keys == ["all"] or len(model_keys) > 1) else "run"
        xtb_only = bool(req["xtb_only"]) if req.get("xtb_only") is not None else True
        prog_cb = lambda pct, msg, partial=None: self._emit_progress(
            req_id, f"simulation/{action_name}", pct, msg, partial_simulation=partial
        )
        live_step_delay = 0.035 if self._client is not None else 0.0

        if self.raw_df_provider is not None:
            raw_df = self.raw_df_provider(stock_ids)
            sim_out = self.simulator.run_simulation_from_dataframe(
                raw_df=raw_df,
                model_keys=model_keys,
                horizon=horizon,
                initial_capital=initial_capital,
                deduction_cfg=ded_cfg,
                simulation_mode=simulation_mode,
                allocation_mode=allocation_mode,
                max_allocation_pct=max_allocation_pct,
                ranking_horizon=ranking_horizon,
                round_whole_shares=round_whole_shares,
                filter_unprofitable_after_fees=filter_unprofitable,
                top_k=top_k,
                simulation_days=simulation_days,
                sim_start_date=sim_start_date,
                sim_end_date=sim_end_date,
                min_predicted_return_pct=min_ret_pct,
                min_predicted_category=min_cat,
                stop_loss_pct=stop_loss,
                take_profit_pct=take_profit,
                allow_short=allow_short,
                thresholds=thresholds,
                progress_callback=prog_cb,
                step_delay_sec=live_step_delay,
                xtb_only=xtb_only,
            )
        else:
            sim_out = self.simulator.run_simulation_for_stocks(
                stock_ids=stock_ids,
                max_stocks=max_stocks,
                model_keys=model_keys,
                horizon=horizon,
                initial_capital=initial_capital,
                deduction_cfg=ded_cfg,
                simulation_mode=simulation_mode,
                allocation_mode=allocation_mode,
                max_allocation_pct=max_allocation_pct,
                ranking_horizon=ranking_horizon,
                round_whole_shares=round_whole_shares,
                filter_unprofitable_after_fees=filter_unprofitable,
                top_k=top_k,
                simulation_days=simulation_days,
                sim_start_date=sim_start_date,
                sim_end_date=sim_end_date,
                min_predicted_return_pct=min_ret_pct,
                min_predicted_category=min_cat,
                stop_loss_pct=stop_loss,
                take_profit_pct=take_profit,
                allow_short=allow_short,
                thresholds=thresholds,
                loader=self.loader,
                progress_callback=prog_cb,
                step_delay_sec=live_step_delay,
                xtb_only=xtb_only,
            )

        return {
            "action": action_name,
            "xtb_only": xtb_only,
            "requested_models": model_keys,
            **sim_out,
        }

    def handle_message(
        self,
        topic: str,
        payload: Union[str, bytes, Dict[str, Any]],
        publish: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req_id = f"sim-{uuid.uuid4().hex[:8]}"
        reply_topic = self.settings.mqtt.publish_topic

        try:
            req = self._parse_payload(payload)
            req_id = str(req.get("request_id", req_id))
            reply_topic = str(req.get("reply_topic", self.settings.mqtt.publish_topic))

            sub_map = self.settings.mqtt.subscribe_topics
            action = str(req.get("action", "")).lower().strip()

            self._emit_progress(req_id, action or topic, 2, f"Received simulation request on '{topic}' (id={req_id})")

            if topic == sub_map.get("config", "simulation/config") or action == "config":
                body = self._handle_config(req)
            elif topic == sub_map.get("compare", "simulation/compare") or action == "compare":
                body = self._handle_simulation(req, force_all=True, req_id=req_id)
            elif topic == sub_map.get("run", "simulation/run") or action in ("run", "simulate", ""):
                body = self._handle_simulation(req, force_all=False, req_id=req_id)
            else:
                raise ValueError(f"Unsupported simulation MQTT topic '{topic}' or action '{action}'.")

            elapsed = round(time.perf_counter() - t0, 4)
            self._emit_progress(
                req_id,
                str(body.get("action", action or topic)),
                100,
                f"Finished simulation '{body.get('action', topic)}' in {elapsed:.2f}s.",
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
            self._emit_progress(req_id, topic, 100, f"Simulation error on '{topic}': {exc}", status="error")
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
        client = _create_paho_client()
        self._client = client
        client.on_connect = self._on_connect
        client.on_message = self._on_message
        logger.info(
            "Starting SimulationService MQTT worker connecting to %s:%d...",
            self.settings.mqtt.host,
            self.settings.mqtt.port,
        )
        client.connect(self.settings.mqtt.host, self.settings.mqtt.port, keepalive=60)
        client.loop_forever()
