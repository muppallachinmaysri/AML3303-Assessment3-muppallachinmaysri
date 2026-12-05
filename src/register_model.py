"""Step 5 — pick the best run and register it in the MLflow Model Registry.

Selection rule: lowest test RMSE (dollars). The winning version gets the
alias `champion` (MLflow 2.9+ aliases replace the deprecated Staging/Production
stages), so downstream services load `models:/staywise-price-predictor@champion`.

Usage:
    python -m src.register_model
    python -m src.register_model --metric test_mae
"""
import argparse
import logging

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src import config
from src.preprocessing import RAW_INPUT_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("register")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", default="test_rmse", help="metric to minimise")
    args = parser.parse_args()

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    exp = client.get_experiment_by_name(config.MLFLOW_EXPERIMENT_NAME)
    if exp is None:
        raise SystemExit("Experiment not found — run `python -m src.train` first.")

    runs = mlflow.search_runs([exp.experiment_id], filter_string="attributes.status = 'FINISHED'",
                              order_by=[f"metrics.{args.metric} ASC"])
    cols = ["run_id", "tags.mlflow.runName", "metrics.test_rmse", "metrics.test_mae", "metrics.test_r2"]
    print("\n=== Top runs ===")
    print(runs[cols].head(5).to_string(index=False))

    best = runs.iloc[0]
    run_id, run_name = best["run_id"], best["tags.mlflow.runName"]
    logger.info("Best run: %s (%s) %s=%.3f", run_name, run_id, args.metric, best[f"metrics.{args.metric}"])

    # Register the model artifact of the best run
    model_uri = best.get("tags.model_uri") or f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri, config.REGISTERED_MODEL_NAME, tags={"source_run_id": run_id})
    client.update_registered_model(
        config.REGISTERED_MODEL_NAME,
        description="Predicts the nightly price (USD) of a StayWise/Airbnb listing in NYC from "
                    "location, room type, availability, review activity and listing title. "
                    "Input: raw listing columns. Output: price in dollars.",
    )
    client.update_model_version(
        config.REGISTERED_MODEL_NAME, mv.version,
        description=f"{run_name} — test RMSE ${best['metrics.test_rmse']:.2f}, "
                    f"MAE ${best['metrics.test_mae']:.2f}, R2 {best['metrics.test_r2']:.3f}",
    )
    client.set_model_version_tag(config.REGISTERED_MODEL_NAME, mv.version, "model_type", run_name)
    client.set_model_version_tag(config.REGISTERED_MODEL_NAME, mv.version, "selection_metric", args.metric)
    client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, "champion", mv.version)
    client.set_tag(run_id, "stage", "registered-champion")
    logger.info("Registered %s version %s with alias @champion", config.REGISTERED_MODEL_NAME, mv.version)

    # Smoke test: load from the registry and price a brand-new listing
    model = mlflow.pyfunc.load_model(f"models:/{config.REGISTERED_MODEL_NAME}@champion")
    new_listing = pd.DataFrame([{
        "name": "Sunny 1BR loft with skyline view near Central Park",
        "neighbourhood_group": "Manhattan", "neighbourhood": "Upper West Side",
        "latitude": 40.7870, "longitude": -73.9754, "room_type": "Entire home/apt",
        "minimum_nights": 2, "number_of_reviews": 0, "last_review": None, "reviews_per_month": None,
        "calculated_host_listings_count": 1, "availability_365": 200,
    }])[RAW_INPUT_COLUMNS]
    price = float(model.predict(new_listing)[0])
    print(f"\nSmoke test — predicted nightly price for a new UWS loft: ${price:,.0f}")


if __name__ == "__main__":
    main()
