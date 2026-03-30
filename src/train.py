import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
import mlflow
import mlflow.lightgbm
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from src.transform import transform_profit_data, transform_delivery_data, CONFIG


def train_and_save_models():
    # 1. Profitability Model
    print("Training Profitability Model...")
    df_p = pd.read_csv(CONFIG["paths"]["processed_profit_data"])
    X_p, y_p = transform_profit_data(df_p)
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        X_p,
        y_p,
        test_size=CONFIG["training"]["test_size"],
        random_state=CONFIG["training"]["random_state"],
    )

    def objective_profit(trial):
        params = {
            "objective": "regression",
            "metric": "mae",
            "verbosity": -1,
            "num_leaves": trial.suggest_int(
                "num_leaves",
                CONFIG["training"]["profit_tuning"]["num_leaves_range"][0],
                CONFIG["training"]["profit_tuning"]["num_leaves_range"][1],
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                CONFIG["training"]["profit_tuning"]["learning_rate_range"][0],
                CONFIG["training"]["profit_tuning"]["learning_rate_range"][1],
                log=True,
            ),
        }
        dtrain = lgb.Dataset(X_train_p, label=y_train_p)
        model = lgb.train(
            params, dtrain, num_boost_round=CONFIG["training"]["num_boost_round_tuning"]
        )
        return mean_absolute_error(y_test_p, model.predict(X_test_p))

    mlflow.set_experiment("Resourcing_Profitability")
    study_p = optuna.create_study(direction="minimize")
    study_p.optimize(objective_profit, n_trials=CONFIG["training"]["optuna_trials"])

    with mlflow.start_run(run_name="final_profit_model"):
        best_p = lgb.LGBMRegressor(**study_p.best_params, verbose=-1)
        best_p.fit(X_train_p, y_train_p)
        joblib.dump(best_p, CONFIG["paths"]["profit_model_path"])
        mlflow.lightgbm.log_model(best_p, "profit_model")
        print(
            f"Profit Model Saved. MAE: {mean_absolute_error(y_test_p, best_p.predict(X_test_p)):.4f}"
        )

    # 2. Delivery Model
    print("\nTraining Delivery Time Model...")
    df_d = pd.read_csv(CONFIG["paths"]["processed_delivery_data"])
    X_d, y_d = transform_delivery_data(df_d)
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
        X_d,
        y_d,
        test_size=CONFIG["training"]["test_size"],
        random_state=CONFIG["training"]["random_state"],
    )

    def objective_delivery(trial):
        params = {
            "objective": "regression",
            "metric": "mae",
            "verbosity": -1,
            "num_leaves": trial.suggest_int(
                "num_leaves",
                CONFIG["training"]["delivery_tuning"]["num_leaves_range"][0],
                CONFIG["training"]["delivery_tuning"]["num_leaves_range"][1],
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                CONFIG["training"]["delivery_tuning"]["learning_rate_range"][0],
                CONFIG["training"]["delivery_tuning"]["learning_rate_range"][1],
                log=True,
            ),
        }
        dtrain = lgb.Dataset(X_train_d, label=y_train_d)
        model = lgb.train(
            params, dtrain, num_boost_round=CONFIG["training"]["num_boost_round_tuning"]
        )
        return mean_absolute_error(y_test_d, model.predict(X_test_d))

    mlflow.set_experiment("Delivery_Expectation_Engine")
    study_d = optuna.create_study(direction="minimize")
    study_d.optimize(objective_delivery, n_trials=CONFIG["training"]["optuna_trials"])

    with mlflow.start_run(run_name="final_delivery_model"):
        best_d = lgb.LGBMRegressor(**study_d.best_params, verbose=-1)
        best_d.fit(X_train_d, y_train_d)

        # Calculate MAE for the window range logic
        mae_d = mean_absolute_error(y_test_d, best_d.predict(X_test_d))

        # Save model and MAE metadata
        joblib.dump(
            {"model": best_d, "mae": mae_d}, CONFIG["paths"]["delivery_model_path"]
        )
        mlflow.lightgbm.log_model(best_d, "delivery_model")
        print(f"Delivery Model Saved. MAE: {mae_d:.4f}")


if __name__ == "__main__":
    if not os.path.exists("models"):
        os.makedirs("models")
    train_and_save_models()
