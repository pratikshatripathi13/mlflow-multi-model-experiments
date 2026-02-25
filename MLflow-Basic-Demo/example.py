# Wine Quality Regression with Multiple Models + MLflow

import warnings
import logging
import sys
import pandas as pd
import numpy as np

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

import mlflow
import mlflow.sklearn


# -----------------------------
# MLflow Configuration
# -----------------------------
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("local-demo")

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


# -----------------------------
# Evaluation Function
# -----------------------------
def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":

    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Load dataset
    csv_url = (
        "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
    )

    try:
        data = pd.read_csv(csv_url, sep=";")
    except Exception as e:
        logger.exception("Unable to download CSV. Error: %s", e)
        sys.exit(1)

    # Split dataset
    train, test = train_test_split(data, test_size=0.25, random_state=42)

    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train["quality"]
    test_y = test["quality"]

    # -----------------------------
    # Define 5 Regression Models
    # -----------------------------
    models = {
        "linear_regression": LinearRegression(),
        "elastic_net": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
        "svr": SVR(),
        "random_forest": RandomForestRegressor(random_state=42),
        "decision_tree": DecisionTreeRegressor(random_state=42),
    }

    # -----------------------------
    # Train & Log Each Model
    # -----------------------------
    for model_name, model in models.items():

        with mlflow.start_run(run_name=model_name):

            model.fit(train_x, train_y)
            predictions = model.predict(test_x)

            rmse, mae, r2 = eval_metrics(test_y, predictions)

            # Log model info
            mlflow.log_param("model_type", model_name)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)

            mlflow.sklearn.log_model(model, model_name)

            print(f"\nModel: {model_name}")
            print(f"  RMSE: {rmse}")
            print(f"  MAE : {mae}")
            print(f"  R2  : {r2}")

    print("\nAll models trained and logged successfully.")