#!/usr/bin/env bash
# End-to-end pipeline: S3 upload -> preprocessing + training (MLflow) -> model registration
set -euo pipefail
cd "$(dirname "$0")"
export MLFLOW_DISABLE_AGENT_HINT=1

echo "== 1/3 Uploading raw data to S3"
python -m src.upload_to_s3 --file data/raw/AB_NYC_2019.csv

echo "== 2/3 Training models (data read from S3, runs logged to MLflow)"
python -m src.train --source s3

echo "== 3/3 Registering the best model"
python -m src.register_model

echo "Done. Launch the UI with: mlflow ui --backend-store-uri sqlite:///mlflow.db"
