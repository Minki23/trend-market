from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.features.classification import DEFAULT_THRESHOLDS, assign_categories, normalize_thresholds


def compute_classification_metrics(
    y_true_cat: np.ndarray | pd.Series,
    y_pred_cat: np.ndarray | pd.Series,
) -> Dict[str, float]:
    """Compute category classification metrics across 1-based category IDs (1..K):
    - category_accuracy: exact category match rate
    - within_1_category_accuracy: rate of |pred_cat - true_cat| <= 1
    - macro_f1: macro-averaged F1 score
    - weighted_f1: support-weighted F1 score
    - cohen_kappa: quadratically weighted Cohen's Kappa
    """
    yt = np.asarray(y_true_cat, dtype=np.int32).ravel()
    yp = np.asarray(y_pred_cat, dtype=np.int32).ravel()

    if len(yt) == 0:
        return {
            "category_accuracy": float("nan"),
            "within_1_category_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
            "cohen_kappa": float("nan"),
        }

    cat_acc = float(accuracy_score(yt, yp))
    within_1 = float(np.mean(np.abs(yp - yt) <= 1))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))

    if len(np.unique(yt)) > 1 and len(np.unique(yp)) > 1:
        kappa_val = cohen_kappa_score(yt, yp, weights="quadratic")
        kappa = float(0.0 if np.isnan(kappa_val) else kappa_val)
    else:
        kappa = 0.0

    return {
        "category_accuracy": cat_acc,
        "within_1_category_accuracy": within_1,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cohen_kappa": kappa,
    }


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    thresholds: Optional[Sequence[float]] = None,
    y_true_cat: Optional[np.ndarray | pd.Series] = None,
    y_pred_cat: Optional[np.ndarray | pd.Series] = None,
) -> Dict[str, float]:
    """Compute MAE, RMSE, R2, Direction Accuracy, Pearson, Spearman, plus Category Classification metrics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if len(yt) == 0:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "direction_accuracy": float("nan"),
            "pearson": float("nan"),
            "spearman": float("nan"),
            "category_accuracy": float("nan"),
            "within_1_category_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
            "cohen_kappa": float("nan"),
        }

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if len(yt) > 1 and np.std(yt) > 0 else 0.0
    direction_acc = float(np.mean(np.sign(yp) == np.sign(yt)))

    if len(yt) > 2 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        p_val, _ = pearsonr(yt, yp)
        s_val, _ = spearmanr(yt, yp)
        pearson = float(0.0 if np.isnan(p_val) else p_val)
        spearman = float(0.0 if np.isnan(s_val) else s_val)
    else:
        pearson = 0.0
        spearman = 0.0

    norm_t = normalize_thresholds(thresholds or DEFAULT_THRESHOLDS)
    true_cats = (
        np.asarray(y_true_cat, dtype=np.int32)
        if y_true_cat is not None
        else assign_categories(yt, thresholds=norm_t)
    )
    pred_cats = (
        np.asarray(y_pred_cat, dtype=np.int32)
        if y_pred_cat is not None
        else assign_categories(yp, thresholds=norm_t)
    )
    cls_metrics = compute_classification_metrics(true_cats, pred_cats)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "direction_accuracy": direction_acc,
        "pearson": pearson,
        "spearman": spearman,
        **cls_metrics,
    }


def build_prediction_analysis_table(
    df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    thresholds: Optional[Sequence[float]] = None,
    y_true_cat: Optional[np.ndarray | pd.Series] = None,
    y_pred_cat: Optional[np.ndarray | pd.Series] = None,
) -> pd.DataFrame:
    """Create detailed prediction analysis table including actual & predicted categories (Point 37)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    norm_t = normalize_thresholds(thresholds or DEFAULT_THRESHOLDS)

    true_cats = (
        np.asarray(y_true_cat, dtype=np.int32)
        if y_true_cat is not None
        else assign_categories(yt, thresholds=norm_t)
    )
    pred_cats = (
        np.asarray(y_pred_cat, dtype=np.int32)
        if y_pred_cat is not None
        else assign_categories(yp, thresholds=norm_t)
    )

    table = pd.DataFrame(
        {
            "datetime": pd.to_datetime(df["datetime"].values),
            "stock_id": df["stock_id"].values,
            "actual_return": yt,
            "predicted_return": yp,
            "prediction_error": yp - yt,
            "actual_direction": np.sign(yt).astype(np.int8),
            "predicted_direction": np.sign(yp).astype(np.int8),
            "actual_category": true_cats.astype(np.int8),
            "predicted_category": pred_cats.astype(np.int8),
        }
    )
    return table


def analyze_by_stock(pred_table: pd.DataFrame) -> pd.DataFrame:
    """Compute evaluation metrics separately for each stock_id using vectorized groupby (Point 38)."""
    if pred_table.empty:
        return pd.DataFrame(
            columns=["stock_id", "samples", "MAE", "RMSE", "R2", "direction_accuracy", "category_accuracy"]
        )

    work = pd.DataFrame(
        {
            "stock_id": pred_table["stock_id"].values,
            "yt": np.asarray(pred_table["actual_return"], dtype=np.float64),
            "yp": np.asarray(pred_table["predicted_return"], dtype=np.float64),
        }
    )
    err = work["yp"] - work["yt"]
    work["abs_err"] = np.abs(err)
    work["sq_err"] = err * err
    work["dir_match"] = (np.sign(work["yp"]) == np.sign(work["yt"])).astype(np.float64)
    if "actual_category" in pred_table.columns and "predicted_category" in pred_table.columns:
        work["cat_match"] = (
            pred_table["actual_category"].values == pred_table["predicted_category"].values
        ).astype(np.float64)
    else:
        work["cat_match"] = 0.0

    grp = work.groupby("stock_id", sort=True)
    agg = grp.agg(
        samples=("yt", "count"),
        MAE=("abs_err", "mean"),
        mse=("sq_err", "mean"),
        direction_accuracy=("dir_match", "mean"),
        category_accuracy=("cat_match", "mean"),
        yt_var=("yt", lambda s: np.var(s.values, ddof=0)),
    ).reset_index()

    agg["RMSE"] = np.sqrt(agg["mse"])
    agg["R2"] = np.where(agg["yt_var"] > 1e-12, 1.0 - (agg["mse"] / agg["yt_var"]), 0.0)
    agg["stock_id"] = agg["stock_id"].astype(int)
    return agg[["stock_id", "samples", "MAE", "RMSE", "R2", "direction_accuracy", "category_accuracy"]]


def analyze_by_period(pred_table: pd.DataFrame) -> pd.DataFrame:
    """Compute evaluation metrics grouped by calendar year (Point 39)."""
    if pred_table.empty:
        return pd.DataFrame(
            columns=[
                "year",
                "samples",
                "MAE",
                "RMSE",
                "R2",
                "direction_accuracy",
                "category_accuracy",
                "pearson",
                "spearman",
            ]
        )

    work = pred_table.copy()
    work["year"] = pd.to_datetime(work["datetime"]).dt.year
    rows = []
    for year, grp in work.groupby("year", sort=True):
        y_tc = grp["actual_category"].values if "actual_category" in grp.columns else None
        y_pc = grp["predicted_category"].values if "predicted_category" in grp.columns else None
        m = compute_metrics(grp["actual_return"].values, grp["predicted_return"].values, y_true_cat=y_tc, y_pred_cat=y_pc)
        rows.append(
            {
                "year": int(year),
                "samples": len(grp),
                "MAE": m["mae"],
                "RMSE": m["rmse"],
                "R2": m["r2"],
                "direction_accuracy": m["direction_accuracy"],
                "category_accuracy": m["category_accuracy"],
                "pearson": m["pearson"],
                "spearman": m["spearman"],
            }
        )
    return pd.DataFrame(rows)
