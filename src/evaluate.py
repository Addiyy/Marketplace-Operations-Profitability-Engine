import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.transform import transform_profit_data, transform_delivery_data, CONFIG


def evaluate_models():
    print("--- Evaluating Profitability Model ---")
    df_p = pd.read_csv(CONFIG["paths"]["processed_profit_data"])
    X_p, y_p = transform_profit_data(df_p)
    model_p = joblib.load(CONFIG["paths"]["profit_model_path"])
    preds_p = model_p.predict(X_p)

    print(f"MAE: {mean_absolute_error(y_p, preds_p):.4f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_p, preds_p)):.4f}")
    print(f"R2: {r2_score(y_p, preds_p):.4f}")

    print("\n--- Evaluating Delivery Time Model ---")
    df_d = pd.read_csv(CONFIG["paths"]["processed_delivery_data"])
    X_d, y_d = transform_delivery_data(df_d)
    delivery_data = joblib.load(CONFIG["paths"]["delivery_model_path"])
    model_d = delivery_data["model"]
    preds_d = model_d.predict(X_d)

    print(f"MAE: {mean_absolute_error(y_d, preds_d):.4f}")
    # Using 3 days as a standard business benchmark
    print(f"Accuracy within 3 days: {(np.abs(y_d - preds_d) <= 3).mean():.2%}")


if __name__ == "__main__":
    evaluate_models()
