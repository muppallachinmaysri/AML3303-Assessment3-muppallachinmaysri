"""Central configuration for the StayWise price-prediction project.

Every value can be overridden with an environment variable (or a `.env` file
in the project root), so no credentials or bucket names are hard-coded.
"""
import os
from pathlib import Path

try:  # optional: load variables from a local .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- AWS S3
S3_BUCKET = os.getenv("S3_BUCKET", "your-bucket-name")
S3_RAW_KEY = os.getenv("S3_RAW_KEY", "airbnb/raw_data/listings.csv")
S3_PROCESSED_KEY = os.getenv("S3_PROCESSED_KEY", "airbnb/processed_data/listings_clean.csv")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

# ---------------------------------------------------------------- Azure Blob Storage
# Approved alternative to S3 (container = Azure's equivalent of a bucket)
AZURE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
AZURE_CONTAINER = os.getenv("AZURE_CONTAINER", "airbnb")
AZURE_RAW_BLOB = os.getenv("AZURE_RAW_BLOB", "raw_data/listings.csv")
AZURE_PROCESSED_BLOB = os.getenv("AZURE_PROCESSED_BLOB", "processed_data/listings_clean.csv")

# Local copies (used for the one-off upload and as an offline fallback)
LOCAL_RAW_PATH = Path(os.getenv("LOCAL_RAW_PATH", PROJECT_ROOT / "data/raw/AB_NYC_2019.csv"))
LOCAL_PROCESSED_PATH = PROJECT_ROOT / "data/processed/listings_clean.csv"

# ---------------------------------------------------------------- MLflow
# SQLite backend is required for the Model Registry when running locally.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "staywise-airbnb-price-prediction")
# Optional: store run artifacts in S3 too, e.g. s3://your-bucket-name/airbnb/mlflow-artifacts
MLFLOW_ARTIFACT_LOCATION = os.getenv("MLFLOW_ARTIFACT_LOCATION") or None
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "staywise-price-predictor")

# ---------------------------------------------------------------- Modelling
TARGET = "price"
RANDOM_STATE = 42
TEST_SIZE = 0.2
# Business rules for outlier handling (see README / notebook for justification)
PRICE_MIN = 10       # $0 listings are data-entry errors
PRICE_MAX = 1000     # top ~0.5% are luxury/placeholder prices that distort the model
MIN_NIGHTS_CAP = 365 # minimum_nights above a year are treated as errors and capped
# Snapshot date of the dataset (latest review date + 1 day) for recency features
REFERENCE_DATE = "2019-07-09"
