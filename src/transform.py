import pandas as pd
import numpy as np
import yaml
import os


def load_config():
    # Use absolute path to config.yaml relative to this file
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(base_dir, "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


CONFIG = load_config()


def transform_profit_data(df):
    """Transform raw data for the Profitability model."""
    features = [
        "product_weight_g",
        "product_vol_cm3",
        "product_density",
        "distance_km",
        "customer_state",
        "seller_state",
        "product_category_name_english",
        "price",
    ]
    target = "freight_ratio"

    # Basic cleaning
    df = df.dropna(subset=features + [target])
    df = df[df[target] <= CONFIG["transformation"]["profit_outlier_threshold"]]

    # Categorical conversion
    cat_features = CONFIG["transformation"]["categorical_features"]
    for col in cat_features:
        df[col] = df[col].astype("category")

    return df[features], df[target]


def transform_delivery_data(df):
    """Transform raw data for the Delivery Time model."""
    features = [
        "product_weight_g",
        "product_vol_cm3",
        "product_density",
        "distance_km",
        "customer_state",
        "seller_state",
        "product_category_name_english",
        "purchase_hour",
        "purchase_dayofweek",
        "purchase_month",
        "is_weekend",
        "shipping_limit_delta",
        "items_in_order",
    ]
    target = "delivery_time_days"

    # Basic cleaning
    df = df.dropna(subset=features + [target])
    df = df[df[target] <= CONFIG["transformation"]["delivery_max_days"]]

    # Categorical conversion
    cat_features = CONFIG["transformation"]["categorical_features"]
    for col in cat_features:
        df[col] = df[col].astype("category")

    return df[features], df[target]


def preprocess_for_inference(data_dict, model_type="profit"):
    """Prepare a single record or batch for inference."""
    df = pd.DataFrame([data_dict])

    if model_type == "profit":
        features = [
            "product_weight_g",
            "product_vol_cm3",
            "product_density",
            "distance_km",
            "customer_state",
            "seller_state",
            "product_category_name_english",
            "price",
        ]
    else:
        features = [
            "product_weight_g",
            "product_vol_cm3",
            "product_density",
            "distance_km",
            "customer_state",
            "seller_state",
            "product_category_name_english",
            "purchase_hour",
            "purchase_dayofweek",
            "purchase_month",
            "is_weekend",
            "shipping_limit_delta",
            "items_in_order",
        ]

    # Ensure all categorical columns are types correctly
    cat_features = CONFIG["transformation"]["categorical_features"]
    for col in cat_features:
        if col in df.columns:
            df[col] = df[col].astype("category")

    return df[features]
