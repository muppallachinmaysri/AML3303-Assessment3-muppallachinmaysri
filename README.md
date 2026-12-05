# StayWise — Predicting Airbnb Listing Prices with MLflow & Cloud Storage (Azure Blob / AWS S3)

A reproducible machine-learning pipeline that predicts the **optimal nightly price** of a vacation-rental listing from its location, room type, availability, review activity and title. Raw data is stored in **cloud object storage**, and every experiment is tracked, compared and registered with **MLflow**.

> **Cloud storage note:** the brief specifies AWS S3. Because my AWS account was unavailable, the instructor approved **Azure Blob Storage** (Microsoft's equivalent of S3) as the data store. The pipeline supports both: `--source azure` (used for the submitted runs) and `--source s3` (boto3 / s3fs code kept in `src/s3_utils.py`).

---

## 1. Project overview

**Business context.** StayWise hosts set their own prices, and similar properties end up with very different rates. The business wants a model that suggests a competitive nightly price for **new listings**.

**Objectives**

1. Store the raw Airbnb NYC 2019 dataset in cloud storage (Azure Blob Storage; AWS S3 also supported) and read it from there in Python.
2. Clean the data, engineer features and handle outliers.
3. Train and compare several regression models.
4. Track every run (parameters, metrics, artifacts, model) in MLflow and register the best model.
5. Document everything in this repository.

**Result.** A tuned **XGBoost** pipeline (`staywise-price-predictor@champion`) predicts nightly price with **MAE ≈ $43**, **median absolute error ≈ $22** and **R² = 0.51** in dollars (**R² = 0.68** in log-price). Its RMSE is about 8% lower than the linear baseline.

---

## 2. Dataset

[Airbnb NYC 2019](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data): 48,895 listings × 16 columns.

| Column | Type | Description |
|---|---|---|
| `id`, `host_id`, `host_name` | int / str | Identifiers (dropped: no predictive value, and `host_name` is PII) |
| `name` | str | Listing title (used for text features) |
| `neighbourhood_group` | cat | Borough: Manhattan, Brooklyn, Queens, Bronx, Staten Island |
| `neighbourhood` | cat | 221 neighbourhoods |
| `latitude`, `longitude` | float | Coordinates |
| `room_type` | cat | Entire home/apt, Private room, Shared room |
| **`price`** | int | **Target:** nightly price in USD (0 – 10,000) |
| `minimum_nights` | int | Minimum stay (1 – 1,250) |
| `number_of_reviews`, `last_review`, `reviews_per_month` | int / date / float | Review activity (20.6% missing for never-reviewed listings) |
| `calculated_host_listings_count` | int | Listings owned by the host |
| `availability_365` | int | Days available per year |

---

## 3. Repository structure

```
staywise-airbnb-price-prediction/
├── src/
│   ├── config.py               # all settings (Azure/S3 paths, MLflow URI, outlier thresholds), env-overridable
│   ├── azure_utils.py          # Azure Blob helpers: create container, upload, read, write back
│   ├── upload_to_azure.py      # STEP 1 (Azure): upload the raw CSV and verify it
│   ├── s3_utils.py             # boto3 + s3fs helpers for AWS S3, and load_raw_data() entry point
│   ├── upload_to_s3.py         # STEP 1 (S3 alternative): upload the raw CSV to S3
│   ├── preprocessing.py        # cleaning, outlier rules, FeatureEngineer, ColumnTransformer
│   ├── models.py               # candidate models and hyper-parameters (10 runs)
│   ├── train.py                # STEP 2: load from cloud → clean → train → log to MLflow
│   └── register_model.py       # STEP 3: pick best run → Model Registry (@champion) → smoke test
├── notebooks/
│   ├── 01_data_access_and_eda.ipynb            # cloud data access, data quality, EDA, preprocessing rationale
│   └── 02_model_comparison_and_registry.ipynb  # query MLflow, compare runs, load registered model
├── images/                     # MLflow UI screenshots used in this README
├── reports/model_comparison.csv
├── data/raw/ , data/processed/ # local copies only (git-ignored)
├── run_pipeline_azure.bat      # Windows: runs steps 1-3 end to end with Azure
├── run_pipeline.sh             # macOS/Linux: runs steps 1-3 end to end with S3
├── requirements.txt
├── .env.example                # template for Azure / AWS / MLflow settings
└── .gitignore
```

### Workflow

```
 local CSV ──upload_to_azure.py──▶ Azure Blob: airbnb/raw_data/listings.csv
            (or upload_to_s3.py ──▶ s3://<bucket>/airbnb/raw_data/listings.csv)
                                           │  azure-storage-blob  (or boto3 / s3fs)
                                           ▼
                         train.py: clean_data()  ──▶ airbnb/processed_data/listings_clean.csv
                                           │
                     stratified 80/20 split (by room_type)
                                           │
     ┌─────────────── sklearn Pipeline (fit on train only) ───────────────┐
     │ FeatureEngineer → impute/scale │ one-hot │ target-encode → model   │
     │       wrapped in TransformedTargetRegressor(log1p ↔ expm1)         │
     └────────────────────────────────────────────────────────────────────┘
                                           │  10 runs: params, metrics, plots, model
                                           ▼
                                MLflow Tracking (mlflow.db)
                                           │  register_model.py: lowest test RMSE
                                           ▼
                    MLflow Model Registry: staywise-price-predictor @champion
```

---

## 4. Setup & execution

### 4.1 Prerequisites
* Python 3.10+
* **Azure:** a storage account (Azure for Students works) and its connection string, **or**
* **AWS:** an IAM user/role allowed to `s3:CreateBucket`, `s3:PutObject`, `s3:GetObject`, `s3:ListBucket`

### 4.2 Install

```bash
git clone https://github.com/<your-username>/staywise-airbnb-price-prediction.git
cd staywise-airbnb-price-prediction
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4.3 Configure cloud storage

```bash
cp .env.example .env               # Windows: copy .env.example .env
```

**Azure Blob Storage (used for the submitted runs)**
1. Azure portal → **Storage accounts** → **Create** (e.g. name `staywiseairbnb<yourname>`, Standard, LRS).
2. Open the storage account → **Security + networking → Access keys** → copy **Connection string**.
3. Paste it into `.env` as `AZURE_STORAGE_CONNECTION_STRING=...`. The container `airbnb` is created automatically.

**AWS S3 (alternative)**: fill `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `S3_BUCKET` in `.env` (or run `aws configure`). Bucket names must be globally unique.

### 4.4 Run the pipeline

Place the raw file at `data/raw/AB_NYC_2019.csv`, then run the steps:

```bash
# 1. Upload the raw dataset to Azure Blob Storage (creates the container if needed)
python -m src.upload_to_azure --file data/raw/AB_NYC_2019.csv

# 2. Read from Azure, preprocess, train 10 model configurations, log everything to MLflow
python -m src.train --source azure
python -m src.train --source azure --cv-folds 0   # faster: skip 3-fold cross-validation

# 3. Register the best run in the MLflow Model Registry
python -m src.register_model
```

On Windows, `run_pipeline_azure.bat` runs all three steps.

**AWS S3 instead:** `python -m src.upload_to_s3 --file data/raw/AB_NYC_2019.csv`, then `python -m src.train --source s3` (add `--s3-method s3fs` to read with s3fs), then `python -m src.register_model` (or `./run_pipeline.sh`).

`--source local` reads `data/raw/AB_NYC_2019.csv` directly, for offline development.

### 4.5 Open the MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
# open http://127.0.0.1:5000
```

### 4.6 Notebooks

```bash
jupyter notebook notebooks/
```

### 4.7 Use the registered model

```python
import mlflow, pandas as pd
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pyfunc.load_model("models:/staywise-price-predictor@champion")

listing = pd.DataFrame([{
    "name": "Cozy private room near subway", "neighbourhood_group": "Brooklyn",
    "neighbourhood": "Bushwick", "latitude": 40.6958, "longitude": -73.9171,
    "room_type": "Private room", "minimum_nights": 2, "number_of_reviews": 0,
    "last_review": None, "reviews_per_month": None,
    "calculated_host_listings_count": 1, "availability_365": 180,
}])
print(model.predict(listing))   # predicted nightly price in USD
```

The registered artifact is the **whole pipeline**: it takes raw listing fields and returns dollars. Training and serving apply the same preprocessing.

---

## 5. Data cleaning & preprocessing

| Issue found in EDA | Action |
|---|---|
| `id`, `host_id`, `host_name` | Dropped (identifiers / PII) |
| 11 listings priced **$0** | Removed (invalid) |
| 239 listings priced **> $1,000** (0.49%), incl. $9,999 / $10,000 placeholders | Removed as outliers |
| Target skew ≈ 19 | Model trained on **`log1p(price)`**, predictions converted back with `expm1` |
| `minimum_nights` up to 1,250 | Capped at 365, plus `log1p` and an `is_long_stay` (≥ 30 nights) flag |
| `reviews_per_month` missing (10,052) | All belong to never-reviewed listings, so filled with 0 |
| `last_review` missing | Converted to `days_since_last_review` (median-imputed) plus a `has_reviews` flag |
| `neighbourhood` (221 levels) | **Target encoding** (cross-fitted inside the pipeline, no leakage) |
| `neighbourhood_group`, `room_type` | One-hot encoding |
| Latitude / longitude | Plus haversine **distance to Times Square** and **Downtown Brooklyn** |
| No amenity columns | **Title features**: length, word count, 9 keyword flags (`luxury`, `loft`, `studio`, `view`, `family/3BR`, `cozy`, `shared`…) |
| Different scales | Median imputation and `StandardScaler` |

In total, 250 rows (0.51%) were removed and 48,645 listings were kept. The split is 80/20, stratified by `room_type`. Every encoder and scaler is fitted on the training split only.

---

## 6. Models & experiment tracking

Each configuration below is a separate MLflow run:

| Logged item | Content |
|---|---|
| **Parameters** | model family, estimator, all hyper-parameters (`hp_*`), cloud data source URI, outlier thresholds, split size, seeds, train/test sizes |
| **Metrics** | test & train RMSE, MAE, median AE, R², MAPE (in $), RMSE/R² on log scale, 3-fold CV RMSE mean ± std, training time |
| **Artifacts** | predicted-vs-actual plot, residual histogram, feature-importance plot + CSV, cleaning report JSON, sample predictions |
| **Dataset** | cleaned dataset logged as an MLflow input with its cloud source URI |
| **Model** | full sklearn pipeline with input/output signature and input example |
| **Tags** | project, model family, stage (`experimentation` / `registered-champion`) |

### Results (test set, 9,729 listings, data loaded from Azure Blob Storage)

| Run | Test RMSE ($) | Test MAE ($) | R² ($) | CV RMSE ($) |
|---|---:|---:|---:|---:|
| **xgboost_1000trees_tuned** | **83.41** | **42.97** | **0.508** | **81.73** |
| xgboost_500trees | 83.88 | 43.19 | 0.502 | 82.22 |
| lightgbm_63leaves | 83.95 | 43.19 | 0.501 | 81.88 |
| hist_gradient_boosting | 84.83 | 43.60 | 0.491 | 83.51 |
| random_forest_deep | 85.38 | 43.49 | 0.484 | 83.58 |
| random_forest_depth15 | 86.30 | 44.04 | 0.473 | 84.24 |
| linear_regression | 90.44 | 46.86 | 0.421 | 88.49 |
| ridge_alpha1 | 90.44 | 46.86 | 0.421 | 88.49 |
| ridge_alpha10 | 90.45 | 46.86 | 0.421 | 88.51 |
| lasso_alpha0.001 | 90.62 | 46.84 | 0.419 | 88.67 |

For the champion model, other logged metrics are: median absolute error $21.92, MAPE 28.9%, R² on log-price 0.684, train RMSE $60.37. The full table for every run is in `reports/model_comparison.csv` and in the MLflow UI.

**Selection & registration.** `register_model.py` picks the run with the lowest test RMSE, registers it as a new version of **`staywise-price-predictor`** (version 2 in the screenshots below, because the registration script was run twice on the same run), adds a description and tags (source run, model type, selection metric), and assigns the alias **`@champion`**. Aliases replace the Staging/Production stages, which are deprecated since MLflow 2.9. Finally, the script loads the model back from the registry and prices a test listing.

---

## 7. Screenshots

**Raw dataset stored in Azure Blob Storage** (`staywisechinmay1` → container `airbnb` → `raw_data/listings.csv`)
![Azure Blob Storage](images/00_azure_blob_storage.png.png)

**MLflow records the Azure data source for every run** (`data_source` parameter)
![Azure data source in MLflow](images/04b_azure_data_source.png)

### MLflow UI

**Experiment runs, sorted by test RMSE, with metric columns**
![Runs table](images/01_experiment_runs_table.png)

**Metric charts across all runs**
![Run charts](images/02_experiment_runs_charts.png)

**Run comparison: parallel coordinates of hyper-parameters vs test RMSE**
![Compare runs](images/03_compare_runs.png)

**Best run: overview with tags, dataset and linked registered model**
![Best run](images/04_best_run_overview.png)

**Best run: logged artifacts (diagnostic plots, reports)**
![Artifacts](images/05_best_run_artifacts.png)

**Model Registry: `staywise-price-predictor` with the `@champion` alias**
![Registered model](images/06_registered_model_champion.png.png)

**Registered model version: description, tags, signature**
![Model version](images/07_model_version.png)

---

## 8. Key insights & observations

1. **Room type is the main price driver.** Room-type indicators account for about 67% of the XGBoost feature importance. Median prices are about $160 for an entire home, $70 for a private room and $45 for a shared room.
2. **Location is next.** Manhattan has the highest prices, and prices fall steadily with distance from Times Square. Target encoding captures the 221 neighbourhoods in a single dense feature.
3. **Listing titles help in place of amenity data.** Keywords such as *family / 3BR*, *studio*, *luxury* and *loft* rank among the top 10 features. They partly stand in for size and amenity information, which the dataset lacks.
4. **Using log price was important.** Prices are very skewed. Training on `log1p(price)` improves results and lets the model optimise relative error, which fits a pricing tool.
5. **Gradient-boosted trees work best.** XGBoost and LightGBM beat linear models by about $7 RMSE and $3.9 MAE because they capture interactions (e.g. room type × borough) and non-linear distance effects. Regularising the linear model (Ridge/Lasso) made no difference, so the linear models were limited by bias, not by overfitting.
6. **Overfitting stays under control.** The deep random forest and the tuned XGBoost fit the training set closely (train RMSE ≈ $60). Their CV RMSE (≈ $82) is still close to the test RMSE (≈ $83), with low variance across folds (std < $1.1), so the ranking holds up.
7. **Errors are larger for expensive listings.** The median error is only about $22, but RMSE (≈ $83) is driven by listings above $400. Their prices depend on factors the data does not contain (size, amenities, photos, quality). Typical MAPE is about 29%.
8. **Ceiling of this dataset.** An R² of about 0.5 in dollars (0.68 in log) is typical for this public dataset. Larger gains would need richer data: bedrooms, bathrooms, amenities, review scores, seasonality or calendar data.

---

## 9. Reproducibility notes
* Fixed seeds (`RANDOM_STATE = 42`), deterministic cleaning rules in `src/config.py`.
* Data, `mlruns/` and `mlflow.db` are git-ignored. Re-running the pipeline recreates them.
* Credentials (Azure connection string, AWS keys) come from `.env` and are never committed.
