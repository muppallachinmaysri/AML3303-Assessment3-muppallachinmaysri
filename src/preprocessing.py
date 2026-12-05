"""Data cleaning, outlier handling and feature engineering.

Two layers:
1. `clean_data` — row-level cleaning applied once to the raw data
   (duplicates, invalid prices, price outliers, impossible values).
2. `FeatureEngineer` + `build_preprocessor` — scikit-learn transformers that sit
   INSIDE the model pipeline, so the registered model accepts raw listing
   columns and the exact same transformations run at training and serving time
   (no train/serve skew, no leakage: encoders/scalers are fit on train only).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src import config

logger = logging.getLogger(__name__)

# Columns a new listing must provide to get a price prediction
RAW_INPUT_COLUMNS = [
    "name", "neighbourhood_group", "neighbourhood", "latitude", "longitude", "room_type",
    "minimum_nights", "number_of_reviews", "last_review", "reviews_per_month",
    "calculated_host_listings_count", "availability_365",
]
# Identifier / personal columns with no predictive value (and PII for host_name)
DROP_COLUMNS = ["id", "host_id", "host_name"]

# Reference landmarks (lat, lon) for distance features
TIMES_SQUARE = (40.7580, -73.9855)
DOWNTOWN_BK = (40.6928, -73.9903)

NAME_KEYWORDS = {
    "kw_luxury": r"luxur|penthouse|deluxe|upscale",
    "kw_spacious": r"spacious|large|huge|big",
    "kw_cozy": r"cozy|cosy|small|tiny|cute",
    "kw_studio": r"studio",
    "kw_loft": r"loft",
    "kw_view": r"view|skyline|rooftop|terrace|balcony",
    "kw_private": r"private",
    "kw_shared": r"shared|bunk|hostel|dorm",
    "kw_family": r"family|group|sleeps|bedrooms|\b[3-9]\s?br\b|\b[3-9]\s?bed",
}

CATEGORICAL_ONEHOT = ["neighbourhood_group", "room_type"]
CATEGORICAL_TARGET = ["neighbourhood"]


# ---------------------------------------------------------------- cleaning
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Row-level cleaning. Returns the cleaned frame and a log of what changed."""
    report = {"rows_raw": len(df)}
    df = df.copy()

    df = df.drop_duplicates(subset="id")
    report["duplicates_removed"] = report["rows_raw"] - len(df)

    # Invalid / extreme target values
    n = len(df)
    df = df[df[config.TARGET] >= config.PRICE_MIN]
    report["price_below_min_removed"] = n - len(df)
    n = len(df)
    df = df[df[config.TARGET] <= config.PRICE_MAX]
    report["price_above_max_removed"] = n - len(df)

    # Impossible / extreme feature values
    report["min_nights_capped"] = int((df["minimum_nights"] > config.MIN_NIGHTS_CAP).sum())
    df["minimum_nights"] = df["minimum_nights"].clip(upper=config.MIN_NIGHTS_CAP)

    # Missing values that have an obvious meaning
    report["reviews_per_month_filled"] = int(df["reviews_per_month"].isna().sum())
    df.loc[df["number_of_reviews"] == 0, "reviews_per_month"] = 0.0
    df["name"] = df["name"].fillna("")

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    report["rows_clean"] = len(df)
    report["rows_removed_pct"] = round(100 * (1 - len(df) / report["rows_raw"]), 2)
    logger.info("Cleaning report: %s", report)
    return df.reset_index(drop=True), report


# ---------------------------------------------------------------- features
def _haversine_km(lat, lon, ref):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat, lon, ref[0], ref[1]])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless feature engineering on raw listing columns."""

    def __init__(self, reference_date: str = config.REFERENCE_DATE):
        self.reference_date = reference_date

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        ref = pd.Timestamp(self.reference_date)

        # Review recency / activity
        last = pd.to_datetime(X["last_review"], errors="coerce")
        X["has_reviews"] = (X["number_of_reviews"].fillna(0) > 0).astype(int)
        X["days_since_last_review"] = (ref - last).dt.days
        X["reviews_per_month"] = X["reviews_per_month"].fillna(0)
        X["log_number_of_reviews"] = np.log1p(X["number_of_reviews"].fillna(0))

        # Booking constraints & host behaviour
        X["minimum_nights"] = X["minimum_nights"].clip(upper=config.MIN_NIGHTS_CAP)
        X["log_minimum_nights"] = np.log1p(X["minimum_nights"])
        X["is_long_stay"] = (X["minimum_nights"] >= 30).astype(int)
        X["log_host_listings"] = np.log1p(X["calculated_host_listings_count"])
        X["is_multi_listing_host"] = (X["calculated_host_listings_count"] > 1).astype(int)
        X["is_unavailable"] = (X["availability_365"] == 0).astype(int)

        # Location
        X["dist_times_square_km"] = _haversine_km(X["latitude"], X["longitude"], TIMES_SQUARE)
        X["dist_downtown_bk_km"] = _haversine_km(X["latitude"], X["longitude"], DOWNTOWN_BK)

        # Listing title (proxy for amenities / size, which the dataset lacks)
        name = X["name"].fillna("").astype(str).str.lower()
        X["name_length"] = name.str.len()
        X["name_word_count"] = name.str.split().str.len().fillna(0)
        for col, pattern in NAME_KEYWORDS.items():
            X[col] = name.str.contains(pattern, regex=True).astype(int)

        return X.drop(columns=["name", "last_review", "number_of_reviews",
                               "calculated_host_listings_count"])


NUMERIC_FEATURES = [
    "latitude", "longitude", "minimum_nights", "reviews_per_month", "availability_365",
    "has_reviews", "days_since_last_review", "log_number_of_reviews", "log_minimum_nights",
    "is_long_stay", "log_host_listings", "is_multi_listing_host", "is_unavailable",
    "dist_times_square_km", "dist_downtown_bk_km", "name_length", "name_word_count",
    *NAME_KEYWORDS.keys(),
]


def build_preprocessor() -> Pipeline:
    """FeatureEngineer -> impute/scale numerics, one-hot small categoricals,
    target-encode the high-cardinality `neighbourhood` (221 levels)."""
    numeric = Pipeline([
        # days_since_last_review is NaN for never-reviewed listings; the
        # has_reviews flag carries that signal, the median is a neutral fill.
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    columns = ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_ONEHOT),
            ("te", TargetEncoder(target_type="continuous", random_state=config.RANDOM_STATE), CATEGORICAL_TARGET),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", FeatureEngineer()), ("columns", columns)])
