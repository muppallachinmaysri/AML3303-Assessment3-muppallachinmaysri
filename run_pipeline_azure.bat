@echo off
REM End-to-end pipeline on Windows: Azure upload -> training (MLflow) -> model registration
cd /d "%~dp0"
set MLFLOW_DISABLE_AGENT_HINT=1

echo == 1/3 Uploading raw data to Azure Blob Storage
python -m src.upload_to_azure --file data/raw/AB_NYC_2019.csv || exit /b 1

echo == 2/3 Training models (data read from Azure, runs logged to MLflow)
python -m src.train --source azure || exit /b 1

echo == 3/3 Registering the best model
python -m src.register_model || exit /b 1

echo Done. Launch the UI with: mlflow ui --backend-store-uri sqlite:///mlflow.db
