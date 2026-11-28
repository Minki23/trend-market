from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_zero_baseline() -> Pipeline:
    """Build baseline predicting 0.0 return (assumption that stock price remains unchanged, Point 36)."""
    return Pipeline(
        [
            ("model", DummyRegressor(strategy="constant", constant=0.0)),
        ]
    )


def build_linear_regression(alpha: float = 1e-2) -> Pipeline:
    """Build LinearRegression wrapped with StandardScaler and minimal Tikhonov stabilization
    so ordinary least squares remains well-conditioned even when n_samples <= n_features (e.g. 67 rows vs 107 features).
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=float(alpha), solver="svd")),
        ]
    )
