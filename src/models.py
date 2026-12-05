"""Candidate regression models and the hyper-parameters tried for each.

Every entry becomes one MLflow run. The full pipeline is
    raw listing -> preprocessing -> regressor
wrapped in a TransformedTargetRegressor that trains on log1p(price) (price is
heavily right-skewed) and returns predictions in dollars.
"""
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import RANDOM_STATE
from src.preprocessing import build_preprocessor

RS = RANDOM_STATE

MODEL_GRID = [
    # run name, model family, estimator class, params
    ("linear_regression", "linear_regression", LinearRegression, {}),
    ("ridge_alpha1", "ridge", Ridge, {"alpha": 1.0}),
    ("ridge_alpha10", "ridge", Ridge, {"alpha": 10.0}),
    ("lasso_alpha0.001", "lasso", Lasso, {"alpha": 0.001, "max_iter": 5000}),
    ("random_forest_depth15", "random_forest", RandomForestRegressor,
     {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 5, "n_jobs": -1, "random_state": RS}),
    ("random_forest_deep", "random_forest", RandomForestRegressor,
     {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3, "max_features": 0.5, "n_jobs": -1, "random_state": RS}),
    ("hist_gradient_boosting", "hist_gradient_boosting", HistGradientBoostingRegressor,
     {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31, "random_state": RS}),
    ("xgboost_500trees", "xgboost", XGBRegressor,
     {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
      "colsample_bytree": 0.8, "n_jobs": -1, "random_state": RS}),
    ("xgboost_1000trees_tuned", "xgboost", XGBRegressor,
     {"n_estimators": 1000, "learning_rate": 0.03, "max_depth": 8, "subsample": 0.8,
      "colsample_bytree": 0.7, "min_child_weight": 5, "reg_lambda": 2.0, "n_jobs": -1, "random_state": RS}),
    ("lightgbm_63leaves", "lightgbm", LGBMRegressor,
     {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 63, "subsample": 0.8, "subsample_freq": 1,
      "colsample_bytree": 0.8, "min_child_samples": 20, "random_state": RS, "verbose": -1}),
]


def build_pipeline(estimator_cls, params: dict) -> TransformedTargetRegressor:
    pipe = Pipeline([("preprocess", build_preprocessor()), ("model", estimator_cls(**params))])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
