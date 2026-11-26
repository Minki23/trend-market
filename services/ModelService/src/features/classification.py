from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

DEFAULT_THRESHOLDS: tuple[float, ...] = (-0.05, -0.02, 0.02, 0.05)


def normalize_thresholds(thresholds: Optional[Sequence[float]] = None) -> List[float]:
    """Normalize and validate category return thresholds.
    Accepts either decimal representation (e.g. [-0.05, -0.02, 0.02, 0.05])
    or percentage representation (e.g. [-5, -2, 2, 5] if any |x| >= 1.0).
    Returns a strictly ascending list of float decimals.
    """
    if thresholds is None or len(thresholds) == 0:
        return list(DEFAULT_THRESHOLDS)

    vals = [float(x) for x in thresholds]
    # If any threshold has magnitude >= 1.0 (e.g. -5 for -5%), convert from percentage to decimal
    if any(abs(v) >= 1.0 for v in vals):
        vals = [v / 100.0 for v in vals]

    sorted_vals = sorted(dict.fromkeys(vals))
    if len(sorted_vals) != len(vals):
        raise ValueError(f"Classification thresholds must be strictly unique, got {thresholds}")
    if list(vals) != sorted_vals:
        raise ValueError(f"Classification thresholds must be in ascending order, got {thresholds}")
    return sorted_vals


def assign_categories(
    returns: Union[np.ndarray, pd.Series, Sequence[float], float],
    thresholds: Optional[Sequence[float]] = None,
) -> Union[np.ndarray, int]:
    """Assign 1-based category IDs (1 .. len(thresholds) + 1) based on return thresholds.
    With default thresholds [-0.05, -0.02, 0.02, 0.05]:
      Category 1: (-inf, -0.05]
      Category 2: (-0.05, -0.02]
      Category 3: (-0.02, +0.02]
      Category 4: (+0.02, +0.05]
      Category 5: (+0.05, +inf)
    """
    norm_t = normalize_thresholds(thresholds)
    is_scalar = np.ndim(returns) == 0
    arr = np.asarray(returns, dtype=np.float64)
    # np.digitize with right=True places x <= t[0] into bin 0, t[0] < x <= t[1] into bin 1, etc.
    cats = np.digitize(arr, bins=norm_t, right=True) + 1
    if is_scalar:
        return int(cats.item())
    return cats.astype(np.int32)


def get_category_midpoints(thresholds: Optional[Sequence[float]] = None) -> np.ndarray:
    """Return representative return midpoint for each category 1..K.
    Used to compute expected continuous return from native classifier probability distributions.
    """
    norm_t = normalize_thresholds(thresholds)
    if not norm_t:
        return np.array([0.0], dtype=np.float64)

    # Outer bins use symmetric width extension beyond the first/last threshold
    first_width = (norm_t[1] - norm_t[0]) if len(norm_t) > 1 else max(abs(norm_t[0]), 0.02)
    last_width = (norm_t[-1] - norm_t[-2]) if len(norm_t) > 1 else max(abs(norm_t[-1]), 0.02)

    midpoints: List[float] = [norm_t[0] - 0.5 * first_width]
    for i in range(len(norm_t) - 1):
        midpoints.append(0.5 * (norm_t[i] + norm_t[i + 1]))
    midpoints.append(norm_t[-1] + 0.5 * last_width)
    return np.asarray(midpoints, dtype=np.float64)


def format_category_label(
    category_id: int,
    thresholds: Optional[Sequence[float]] = None,
    custom_labels: Optional[Dict[int, str]] = None,
) -> str:
    """Return human-readable label for a 1-based category ID."""
    norm_t = normalize_thresholds(thresholds)
    n_cats = len(norm_t) + 1
    cid = int(category_id)

    if custom_labels and cid in custom_labels:
        return custom_labels[cid]

    if cid < 1 or cid > n_cats:
        return f"Category {cid}"

    if cid == 1:
        hi_pct = norm_t[0] * 100.0
        return f"1 (-inf to {hi_pct:+.1f}%)"
    if cid == n_cats:
        lo_pct = norm_t[-1] * 100.0
        return f"{cid} ({lo_pct:+.1f}% to +inf)"

    lo_pct = norm_t[cid - 2] * 100.0
    hi_pct = norm_t[cid - 1] * 100.0
    return f"{cid} ({lo_pct:+.1f}% to {hi_pct:+.1f}%)"


def describe_all_categories(
    thresholds: Optional[Sequence[float]] = None,
    custom_labels: Optional[Dict[int, str]] = None,
) -> Dict[int, str]:
    """Return mapping of {category_id: description} for all categories 1..K."""
    norm_t = normalize_thresholds(thresholds)
    n_cats = len(norm_t) + 1
    return {c: format_category_label(c, norm_t, custom_labels=custom_labels) for c in range(1, n_cats + 1)}
