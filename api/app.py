from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from src.predict import get_predictor
from src.transform import CONFIG

app = FastAPI(title="PlexeAI Marketplace Inference Service")


# ---------------- PROFIT REQUEST ----------------
class ProfitRequest(BaseModel):
    product_weight_g: float
    product_vol_cm3: float
    product_density: float
    distance_km: float
    customer_state: str
    seller_state: str
    product_category_name_english: str
    price: float
    explain: Optional[bool] = False


# ---------------- DELIVERY REQUEST ----------------
class DeliveryRequest(BaseModel):
    product_weight_g: float
    product_vol_cm3: float
    product_density: float
    distance_km: float
    customer_state: str
    seller_state: str
    product_category_name_english: str
    purchase_hour: int
    purchase_dayofweek: int
    purchase_month: int
    is_weekend: bool
    shipping_limit_delta: float
    items_in_order: int
    explain: bool = False


@app.get("/health")
def health_check():
    return {"status": "healthy"}


# ---------------- PROFIT ENDPOINT ----------------
@app.post("/predict/profit")
def predict_profit(request: ProfitRequest):
    try:
        predictor = get_predictor()
        ratio = predictor.predict_profit(request.dict())

        estimated_cost = ratio * request.price

        def categorize_risk(r):
            thresholds = CONFIG["inference"]["risk_thresholds"]
            if r > thresholds["extreme"]:
                return "Extreme"
            elif r > thresholds["high"]:
                return "High"
            elif r > thresholds["moderate"]:
                return "Moderate"
            else:
                return "Healthy"

        response = {
            "freight_ratio": ratio,
            "estimated_shipping_cost": estimated_cost,
            "risk_level": categorize_risk(ratio),
        }

        # add explanation if requested
        if request.explain:
            response["top_drivers"] = predictor.explain_profit(request.dict())

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------- DELIVERY ENDPOINT ----------------
@app.post("/predict/delivery")
def predict_delivery(request: DeliveryRequest):
    try:
        predictor = get_predictor()
        data = request.dict()

        result = predictor.predict_delivery(data)
        pred_days = result["predicted_days"]

        # Use offsets from CONFIG
        lower = max(1, pred_days - CONFIG["inference"]["delivery_window_lower_offset"])
        upper = pred_days + CONFIG["inference"]["delivery_window_upper_offset"]

        def delay_risk(days):
            thresholds = CONFIG["inference"]["delay_risk_thresholds"]
            if days > thresholds["high"]:
                return "High"
            elif days > thresholds["moderate"]:
                return "Moderate"
            else:
                return "Low"

        response = {
            "predicted_delivery_days": pred_days,
            "delivery_window": f"{int(lower)}-{int(upper)} days",
            "delay_risk": delay_risk(pred_days),
        }

        # ADD SHAP EXPLANATION
        if request.explain:
            response["top_drivers"] = predictor.explain_delivery(data)

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
