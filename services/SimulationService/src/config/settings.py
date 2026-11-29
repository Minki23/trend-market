import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import yaml
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ENV_PATH = BASE_DIR / ".env"
DEFAULT_CONFIG_PATH = BASE_DIR / "config.yaml"

load_dotenv(dotenv_path=ENV_PATH, override=False)

DEFAULT_THRESHOLDS: tuple[float, ...] = (-0.05, -0.02, 0.02, 0.05)

DEFAULT_REGRESSION_MODELS = [
    "dummy",
    "momentum_baseline",
    "mean_reversion_baseline",
    "linear_regression",
    "ridge",
    "lasso",
    "elastic_net",
    "bayesian_ridge",
    "huber",
    "sgd_regressor",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
    "mlp_regressor",
    "voting_regressor",
]

DEFAULT_CLASSIFICATION_MODELS = [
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
]


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("simulation_service")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = setup_logging()


def normalize_thresholds(thresholds: Optional[Sequence[float]] = None) -> List[float]:
    if thresholds is None or len(thresholds) == 0:
        return list(DEFAULT_THRESHOLDS)
    vals = [float(x) for x in thresholds]
    if any(abs(v) >= 1.0 for v in vals):
        vals = [v / 100.0 for v in vals]
    sorted_vals = sorted(dict.fromkeys(vals))
    return sorted_vals


def assign_categories(
    returns: Union[np.ndarray, Sequence[float], float],
    thresholds: Optional[Sequence[float]] = None,
) -> Union[np.ndarray, int]:
    norm_t = normalize_thresholds(thresholds)
    is_scalar = np.ndim(returns) == 0
    arr = np.asarray(returns, dtype=np.float64)
    cats = np.digitize(arr, bins=norm_t, right=True) + 1
    if is_scalar:
        return int(cats.item())
    return cats.astype(np.int32)


def get_category_midpoints(thresholds: Optional[Sequence[float]] = None) -> np.ndarray:
    norm_t = normalize_thresholds(thresholds)
    if not norm_t:
        return np.array([0.0], dtype=np.float64)
    first_width = (norm_t[1] - norm_t[0]) if len(norm_t) > 1 else max(abs(norm_t[0]), 0.02)
    last_width = (norm_t[-1] - norm_t[-2]) if len(norm_t) > 1 else max(abs(norm_t[-1]), 0.02)
    midpoints: List[float] = [norm_t[0] - 0.5 * first_width]
    for i in range(len(norm_t) - 1):
        midpoints.append(0.5 * (norm_t[i] + norm_t[i + 1]))
    midpoints.append(norm_t[-1] + 0.5 * last_width)
    return np.asarray(midpoints, dtype=np.float64)


def format_category_label(category_id: int, thresholds: Optional[Sequence[float]] = None) -> str:
    norm_t = normalize_thresholds(thresholds)
    n_cats = len(norm_t) + 1
    cid = int(category_id)
    if cid < 1 or cid > n_cats:
        return f"Category {cid}"
    if cid == 1:
        return f"1 (-inf to {norm_t[0] * 100.0:+.1f}%)"
    if cid == n_cats:
        return f"{cid} ({norm_t[-1] * 100.0:+.1f}% to +inf)"
    return f"{cid} ({norm_t[cid - 2] * 100.0:+.1f}% to {norm_t[cid - 1] * 100.0:+.1f}%)"


def describe_all_categories(thresholds: Optional[Sequence[float]] = None) -> Dict[int, str]:
    norm_t = normalize_thresholds(thresholds)
    n_cats = len(norm_t) + 1
    return {c: format_category_label(c, norm_t) for c in range(1, n_cats + 1)}


@dataclass
class DatabaseConfig:
    host: str = "localhost"
    port: int = 5432
    name: str = "stocks"
    user: str = "admin"
    password: str = "admin"
    pool_size: int = 5
    max_overflow: int = 10
    stock_batch_size: int = 200

    @property
    def sqlalchemy_url(self) -> str:
        return f"postgresql+psycopg://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


@dataclass
class MqttConfig:
    host: str = "localhost"
    port: int = 1883
    subscribe_topics: Dict[str, str] = field(
        default_factory=lambda: {
            "run": "simulation/run",
            "compare": "simulation/compare",
            "config": "simulation/config",
        }
    )
    publish_topic: str = "simulation/result"
    progress_topic: str = "simulation/progress"


DEFAULT_TAX_PRESETS: Dict[str, Dict[str, Any]] = {
    "gpw_standard": {
        "key": "gpw_standard",
        "label": "Poland GPW Standard (19% Belka Tax + 0.19% Broker Fee, min 3.00)",
        "tax_rate_pct": 19.0,
        "tax_mode": "loss_offset",
        "commission_pct": 0.19,
        "min_commission": 3.0,
        "slippage_pct": 0.05,
        "fx_fee_pct": 0.0,
        "fixed_fee_per_trade": 0.0,
    },
    "zero_commission": {
        "key": "zero_commission",
        "label": "Zero-Commission Broker (19% Belka Tax + 0% Fee + 0.10% Spread)",
        "tax_rate_pct": 19.0,
        "tax_mode": "loss_offset",
        "commission_pct": 0.0,
        "min_commission": 0.0,
        "slippage_pct": 0.10,
        "fx_fee_pct": 0.0,
        "fixed_fee_per_trade": 0.0,
    },
    "ike_ikze_tax_free": {
        "key": "ike_ikze_tax_free",
        "label": "IKE / IKZE Tax-Free Account (0% Tax + 0.19% Broker Fee, min 3.00)",
        "tax_rate_pct": 0.0,
        "tax_mode": "loss_offset",
        "commission_pct": 0.19,
        "min_commission": 3.0,
        "slippage_pct": 0.05,
        "fx_fee_pct": 0.0,
        "fixed_fee_per_trade": 0.0,
    },
    "foreign_fx_broker": {
        "key": "foreign_fx_broker",
        "label": "Foreign Market + FX Conversion (19% Tax + 0.15% Fee + 0.50% FX)",
        "tax_rate_pct": 19.0,
        "tax_mode": "loss_offset",
        "commission_pct": 0.15,
        "min_commission": 1.0,
        "slippage_pct": 0.05,
        "fx_fee_pct": 0.50,
        "fixed_fee_per_trade": 0.0,
    },
    "zero_friction": {
        "key": "zero_friction",
        "label": "Zero Friction Baseline (0% Tax + 0% Commission + 0% Slippage)",
        "tax_rate_pct": 0.0,
        "tax_mode": "loss_offset",
        "commission_pct": 0.0,
        "min_commission": 0.0,
        "slippage_pct": 0.0,
        "fx_fee_pct": 0.0,
        "fixed_fee_per_trade": 0.0,
    },
}


@dataclass
class SimulationDefaultsConfig:
    initial_capital: float = 10000.0
    default_horizon: int = 2
    allowed_horizons: List[int] = field(default_factory=lambda: [1, 2, 3, 5, 7, 10])
    default_mode: str = "portfolio"
    default_allocation_mode: str = "weighted"
    default_max_allocation_pct: float = 25.0
    default_ranking_horizon: str = "combined_1d_2d"
    default_round_whole_shares: bool = True
    default_filter_unprofitable_after_fees: bool = True
    default_top_k: int = 5
    default_simulation_days: int = 90
    min_predicted_return_pct: float = 0.0
    min_predicted_category: int = 3
    default_preset: str = "gpw_standard"


@dataclass
class Settings:
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    mqtt: MqttConfig = field(default_factory=MqttConfig)
    simulation: SimulationDefaultsConfig = field(default_factory=SimulationDefaultsConfig)
    tax_presets: Dict[str, Dict[str, Any]] = field(default_factory=lambda: dict(DEFAULT_TAX_PRESETS))
    thresholds: List[float] = field(default_factory=lambda: list(DEFAULT_THRESHOLDS))
    models: List[str] = field(default_factory=lambda: list(DEFAULT_REGRESSION_MODELS))
    classification_models: List[str] = field(default_factory=lambda: list(DEFAULT_CLASSIFICATION_MODELS))
    models_dir: Path = field(default_factory=lambda: BASE_DIR / "models")


def _expand_env_vars(obj: Any) -> Any:
    if isinstance(obj, str):
        pattern = re.compile(r"\$\{([^}]+)\}")
        return pattern.sub(lambda m: os.environ.get(m.group(1), ""), obj)
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(item) for item in obj]
    return obj


def load_settings(config_path: Optional[Path] = None) -> Settings:
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: Dict[str, Any] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f) or {}
    expanded = _expand_env_vars(raw_cfg)

    db_raw = expanded.get("database", {})
    db_cfg = DatabaseConfig(
        host=db_raw.get("host") or os.environ.get("DB_HOST", "localhost"),
        port=int(db_raw.get("port") or os.environ.get("DB_PORT", 5432)),
        name=db_raw.get("name") or os.environ.get("DB_NAME", "stocks"),
        user=db_raw.get("user") or os.environ.get("DB_USER", "admin"),
        password=db_raw.get("password") or os.environ.get("DB_PASSWORD", "admin"),
        pool_size=int(db_raw.get("pool_size", 5)),
        max_overflow=int(db_raw.get("max_overflow", 10)),
        stock_batch_size=int(db_raw.get("stock_batch_size", 200)),
    )

    mqtt_raw = expanded.get("mqtt", {})
    mqtt_host = mqtt_raw.get("host") or os.environ.get("MQTT_HOST", "localhost")
    mqtt_port_raw = mqtt_raw.get("port") or os.environ.get("MQTT_PORT", "1883")
    mqtt_port = int(mqtt_port_raw) if str(mqtt_port_raw).strip() else 1883
    mqtt_cfg = MqttConfig(
        host=mqtt_host,
        port=mqtt_port,
        subscribe_topics=mqtt_raw.get(
            "subscribe_topics",
            {
                "run": "simulation/run",
                "compare": "simulation/compare",
                "config": "simulation/config",
            },
        ),
        publish_topic=mqtt_raw.get("publish_topic", "simulation/result"),
        progress_topic=mqtt_raw.get("progress_topic", "simulation/progress"),
    )

    sim_raw = expanded.get("simulation", {})
    sim_cfg = SimulationDefaultsConfig(
        initial_capital=float(sim_raw.get("initial_capital", 10000.0)),
        default_horizon=int(sim_raw.get("default_horizon", 2)),
        allowed_horizons=[int(h) for h in sim_raw.get("allowed_horizons", [1, 2, 3, 5, 7, 10])],
        default_mode=str(sim_raw.get("default_mode", "portfolio")),
        default_allocation_mode=str(sim_raw.get("default_allocation_mode", "weighted")),
        default_max_allocation_pct=float(sim_raw.get("default_max_allocation_pct", 25.0)),
        default_ranking_horizon=str(sim_raw.get("default_ranking_horizon", "combined_1d_2d")),
        default_round_whole_shares=bool(sim_raw.get("default_round_whole_shares", True)),
        default_filter_unprofitable_after_fees=bool(sim_raw.get("default_filter_unprofitable_after_fees", True)),
        default_top_k=int(sim_raw.get("default_top_k", 5)),
        default_simulation_days=int(sim_raw.get("default_simulation_days", 90)),
        min_predicted_return_pct=float(sim_raw.get("min_predicted_return_pct", 0.0)),
        min_predicted_category=int(sim_raw.get("min_predicted_category", 3)),
        default_preset=str(sim_raw.get("default_preset", "gpw_standard")),
    )

    presets = dict(DEFAULT_TAX_PRESETS)
    if isinstance(expanded.get("tax_presets"), dict):
        presets.update(expanded["tax_presets"])

    cls_raw = expanded.get("classification", {})
    thresholds = normalize_thresholds(cls_raw.get("thresholds", list(DEFAULT_THRESHOLDS)))

    # Support pointing to ModelService models dir when running locally
    models_dir = BASE_DIR / "models"
    sibling_models = BASE_DIR.parent / "ModelService" / "models"
    if not models_dir.exists() and sibling_models.exists():
        models_dir = sibling_models

    return Settings(
        database=db_cfg,
        mqtt=mqtt_cfg,
        simulation=sim_cfg,
        tax_presets=presets,
        thresholds=thresholds,
        models_dir=models_dir,
    )
