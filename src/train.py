"""Steps 2-4 — load from S3, clean, train every candidate model and track it in MLflow.

Usage:
    python -m src.train --source azure       # read raw data from Azure Blob Storage
    python -m src.train                      # read raw data from S3 (default)
    python -m src.train --source local       # offline fallback: data/raw/AB_NYC_2019.csv
    python -m src.train --s3-method s3fs     # use s3fs instead of boto3
    python -m src.train --cv-folds 0         # skip cross-validation for a faster run
"""
from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from src import config
from src.models import MODEL_GRID, build_pipeline
from src.preprocessing import RAW_INPUT_COLUMNS, clean_data
from src.s3_utils import load_raw_data, write_csv_s3

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("train")


# ---------------------------------------------------------------- helpers
def regression_metrics(y_true, y_pred) -> dict:
    y_pred = np.clip(y_pred, 0, None)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "rmse_log": float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))),
        "r2_log": float(r2_score(np.log1p(y_true), np.log1p(y_pred))),
    }


def get_feature_importance(model) -> pd.DataFrame | None:
    """Return feature importances / |coefficients| of the fitted regressor."""
    pipe = model.regressor_
    est = pipe.named_steps["model"]
    names = pipe.named_steps["preprocess"].named_steps["columns"].get_feature_names_out()
    if hasattr(est, "feature_importances_"):
        values = est.feature_importances_
    elif hasattr(est, "coef_"):
        values = np.abs(est.coef_)
    else:
        return None
    imp = pd.DataFrame({"feature": names, "importance": values})
    imp["importance"] = imp["importance"] / imp["importance"].sum()
    return imp.sort_values("importance", ascending=False).reset_index(drop=True)


def save_diagnostic_plots(y_true, y_pred, importance, out_dir: Path, title: str) -> None:
    # Predicted vs actual
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=4, alpha=0.25, color="#2a6fdb")
    lim = [0, config.PRICE_MAX]
    ax.plot(lim, lim, color="#c0392b", lw=1, label="perfect prediction")
    ax.set(xlim=lim, ylim=lim, xlabel="Actual price ($)", ylabel="Predicted price ($)",
           title=f"{title}: predicted vs actual")
    ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "pred_vs_actual.png", dpi=110); plt.close(fig)

    # Residual distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y_pred - y_true, bins=80, range=(-400, 400), color="#2a6fdb", alpha=0.8)
    ax.axvline(0, color="#c0392b", lw=1)
    ax.set(xlabel="Residual: predicted - actual ($)", ylabel="Listings", title=f"{title}: residuals")
    fig.tight_layout(); fig.savefig(out_dir / "residuals_hist.png", dpi=110); plt.close(fig)

    # Feature importance
    if importance is not None:
        top = importance.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.barh(top["feature"], top["importance"], color="#2a6fdb")
        ax.set(xlabel="Relative importance", title=f"{title}: top 20 features")
        fig.tight_layout(); fig.savefig(out_dir / "feature_importance.png", dpi=110); plt.close(fig)
        importance.to_csv(out_dir / "feature_importance.csv", index=False)


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Train and track price models with MLflow")
    parser.add_argument("--source", choices=["s3", "azure", "local"], default="s3")
    parser.add_argument("--s3-method", choices=["boto3", "s3fs"], default="boto3")
    parser.add_argument("--cv-folds", type=int, default=3, help="0 disables cross-validation")
    parser.add_argument("--only", nargs="*", help="train only these model names (e.g. xgboost ridge)")
    args = parser.parse_args()

    # 1. Load raw data from S3 ------------------------------------------------
    raw = load_raw_data(source=args.source, method=args.s3_method)
    if args.source == "s3":
        data_uri = f"s3://{config.S3_BUCKET}/{config.S3_RAW_KEY}"
    elif args.source == "azure":
        from src.azure_utils import blob_uri
        data_uri = blob_uri()
    else:
        data_uri = str(config.LOCAL_RAW_PATH)

    # 2. Clean + persist processed data --------------------------------------
    df, cleaning_report = clean_data(raw)
    config.LOCAL_PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.LOCAL_PROCESSED_PATH, index=False)
    if args.source == "s3":
        write_csv_s3(df)
    elif args.source == "azure":
        from src.azure_utils import write_csv as write_csv_azure
        write_csv_azure(df)

    X = df[RAW_INPUT_COLUMNS]
    y = df[config.TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE,
        stratify=df["room_type"],  # keep room-type mix identical in train & test
    )
    logger.info("Train: %s rows | Test: %s rows", len(X_train), len(X_test))

    # 3. MLflow setup ----------------------------------------------------------
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT_NAME) is None:
        mlflow.create_experiment(config.MLFLOW_EXPERIMENT_NAME,
                                 artifact_location=config.MLFLOW_ARTIFACT_LOCATION)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
    dataset = mlflow.data.from_pandas(df, source=data_uri, targets=config.TARGET, name="ab_nyc_2019_clean")

    grid = [m for m in MODEL_GRID if not args.only or m[1] in args.only or m[0] in args.only]
    results = []

    # 4. Train + log every candidate -------------------------------------------
    for name, family, est_cls, params in grid:
        with mlflow.start_run(run_name=name) as run:
            t0 = time.time()
            model = build_pipeline(est_cls, params)
            model.fit(X_train, y_train)
            train_time = time.time() - t0

            pred_test = model.predict(X_test)
            pred_train = model.predict(X_train)
            test_m = regression_metrics(y_test.values, pred_test)
            train_m = regression_metrics(y_train.values, pred_train)

            # --- params
            mlflow.log_input(dataset, context="training")
            mlflow.log_params({
                "model_type": family, "run_label": name, "estimator": est_cls.__name__,
                "data_source": data_uri, "target_transform": "log1p",
                "test_size": config.TEST_SIZE, "random_state": config.RANDOM_STATE,
                "price_min": config.PRICE_MIN, "price_max": config.PRICE_MAX,
                "min_nights_cap": config.MIN_NIGHTS_CAP,
                "n_train": len(X_train), "n_test": len(X_test),
            })
            mlflow.log_params({f"hp_{k}": v for k, v in params.items()})
            mlflow.set_tags({"project": "staywise-pricing", "model_family": family,
                             "stage": "experimentation"})

            # --- metrics
            mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
            mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
            mlflow.log_metric("train_time_sec", train_time)
            if args.cv_folds:
                cv = KFold(args.cv_folds, shuffle=True, random_state=config.RANDOM_STATE)
                scores = cross_val_score(build_pipeline(est_cls, params), X_train, y_train,
                                         cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
                mlflow.log_metric("cv_rmse_mean", float(-scores.mean()))
                mlflow.log_metric("cv_rmse_std", float(scores.std()))

            # --- artifacts
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                importance = get_feature_importance(model)
                save_diagnostic_plots(y_test.values, pred_test, importance, tmp, name)
                (tmp / "cleaning_report.json").write_text(json.dumps(cleaning_report, indent=2))
                pd.DataFrame({"actual": y_test.values, "predicted": pred_test}).head(500) \
                    .to_csv(tmp / "sample_predictions.csv", index=False)
                mlflow.log_artifacts(str(tmp), artifact_path="diagnostics")

            # --- model (whole pipeline: raw columns in, dollars out)
            example = X_train.head(5)
            signature = infer_signature(example, model.predict(example))
            model_info = mlflow.sklearn.log_model(
                model, name="model", signature=signature, input_example=example,
                code_paths=["src"],
                # cloudpickle: the pipeline contains our custom FeatureEngineer and
                # XGBoost/LightGBM objects, which MLflow's default skops format rejects.
                serialization_format="cloudpickle",
            )

            mlflow.set_tag("model_uri", model_info.model_uri)

            results.append({"run_id": run.info.run_id, "model": name, **params_summary(params),
                            **{f"test_{k}": round(v, 4) for k, v in test_m.items()},
                            "train_time_sec": round(train_time, 1)})
            logger.info("%-24s test RMSE=%.2f  MAE=%.2f  R2=%.3f  R2(log)=%.3f  (%.1fs)",
                        name, test_m["rmse"], test_m["mae"], test_m["r2"], test_m["r2_log"], train_time)

    # 5. Summary ------------------------------------------------------------------
    summary = pd.DataFrame(results).sort_values("test_rmse")
    out = config.PROJECT_ROOT / "reports" / "model_comparison.csv"
    out.parent.mkdir(exist_ok=True)
    summary.to_csv(out, index=False)
    print("\n=== Model comparison (sorted by test RMSE, $) ===")
    print(summary[["model", "test_rmse", "test_mae", "test_r2", "test_r2_log", "train_time_sec"]]
          .to_string(index=False))
    print(f"\nSaved to {out}. Next: python -m src.register_model")


def params_summary(params: dict) -> dict:
    keep = {k: v for k, v in params.items() if k not in ("n_jobs", "random_state", "verbose")}
    return {"hyperparams": json.dumps(keep)}


if __name__ == "__main__":
    main()
