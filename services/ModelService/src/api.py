from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.prediction.predictor import MultiModelComparator, StockPredictor

app = FastAPI(title="Stock Prediction ML Service", version="2.0.0")


class PredictRequest(BaseModel):
    stock_id: int
    model_key: Optional[str] = None
    horizon: Optional[int] = None
    thresholds: Optional[List[float]] = None


class PredictResponse(BaseModel):
    stock_id: int
    horizon: int
    predicted_return: float
    predicted_direction: str
    predicted_category: Optional[int] = None
    category_label: Optional[str] = None
    model_key: Optional[str] = None


class CompareRequest(BaseModel):
    stock_id: int
    horizons: Optional[List[int]] = None
    thresholds: Optional[List[float]] = None
    models: Optional[List[str]] = None
    include_metrics: bool = True


@app.post("/api/predict", response_model=PredictResponse)
def predict_stock(req: PredictRequest) -> PredictResponse:
    """Predict future return and category for a single stock_id (Point 45)."""
    try:
        predictor = StockPredictor(
            model_key=req.model_key,
            horizon=req.horizon,
            thresholds=req.thresholds,
        )
        res = predictor.predict_for_stock(stock_id=req.stock_id, thresholds=req.thresholds)
        return PredictResponse(
            stock_id=res["stock_id"],
            horizon=res["horizon"],
            predicted_return=res["predicted_return"],
            predicted_direction=res["predicted_direction"],
            predicted_category=res.get("predicted_category"),
            category_label=res.get("category_label"),
            model_key=res.get("model_key"),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/compare")
def compare_stock_models(req: CompareRequest) -> Dict[str, Any]:
    """Compare all prediction methods (regression + classification) for a stock across horizons (default [1, 2])."""
    try:
        comparator = MultiModelComparator()
        return comparator.predict_and_compare_for_stocks(
            stock_ids=[req.stock_id],
            model_keys=req.models,
            horizons=req.horizons,
            thresholds=req.thresholds,
            include_metrics=req.include_metrics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
