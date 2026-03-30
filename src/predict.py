import joblib
import pandas as pd
import numpy as np
import os
import shap
from src.transform import preprocess_for_inference, CONFIG


class ModelPredictor:
    def __init__(self):
        self.profit_model = joblib.load(CONFIG["paths"]["profit_model_path"])

        # Delivery model is saved with its MAE
        delivery_data = joblib.load(CONFIG["paths"]["delivery_model_path"])
        self.delivery_model = delivery_data["model"]
        self.delivery_mae = delivery_data["mae"]

        self.profit_explainer = shap.TreeExplainer(self.profit_model)

    def predict_profit(self, data):
        """Returns the predicted freight ratio."""
        X = preprocess_for_inference(data, model_type="profit")
        prediction = self.profit_model.predict(X)[0]
        return float(prediction)

    def predict_delivery(self, data):
        """Returns point prediction and delivery window."""
        X = preprocess_for_inference(data, model_type="delivery")
        pred_days = self.delivery_model.predict(X)[0]
        self.delivery_explainer = shap.TreeExplainer(self.delivery_model)

        # Calculate window based on MAE and CONFIG multipliers
        lower = np.maximum(
            1,
            np.floor(
                pred_days
                - (
                    self.delivery_mae
                    * CONFIG["inference"]["delivery_window_lower_multiplier"]
                )
            ),
        )
        upper = np.ceil(
            pred_days
            + (
                self.delivery_mae
                * CONFIG["inference"]["delivery_window_upper_multiplier"]
            )
        )

        return {
            "predicted_days": float(pred_days),
            "window_min": int(lower),
            "window_max": int(upper),
        }

    def explain_profit(self, data):
        X = preprocess_for_inference(data, model_type="profit")
        shap_values = self.profit_explainer.shap_values(X)[0]

        feature_names = X.columns

        top_features = sorted(
            zip(feature_names, shap_values), key=lambda x: abs(x[1]), reverse=True
        )[: CONFIG["inference"]["shap_top_n"]]

        return [feature for feature, _ in top_features]

    def explain_delivery(self, data):
        X = preprocess_for_inference(data, model_type="delivery")
        shap_values = self.delivery_explainer.shap_values(X)[0]

        feature_names = X.columns

        top_features = sorted(
            zip(feature_names, shap_values), key=lambda x: abs(x[1]), reverse=True
        )[: CONFIG["inference"]["shap_top_n"]]

        return [feature for feature, _ in top_features]


predictor = None


def get_predictor():
    global predictor
    if predictor is None:
        predictor = ModelPredictor()
    return predictor
