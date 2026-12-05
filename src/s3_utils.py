"""Helpers to move the Airbnb dataset in and out of AWS S3.

Credentials are read by boto3 from the standard chain
(env vars AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, ~/.aws/credentials,
or an attached IAM role) — never hard-code them in this repository.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import ClientError

from src import config

logger = logging.getLogger(__name__)


def get_s3_client(region: str = config.AWS_REGION):
    return boto3.client("s3", region_name=region)


def create_bucket_if_missing(bucket: str = config.S3_BUCKET, region: str = config.AWS_REGION) -> None:
    """Create the bucket if it does not exist yet (idempotent)."""
    s3 = get_s3_client(region)
    try:
        s3.head_bucket(Bucket=bucket)
        logger.info("Bucket s3://%s already exists", bucket)
    except ClientError as err:
        code = err.response["Error"]["Code"]
        if code not in ("404", "NoSuchBucket"):
            raise
        kwargs = {"Bucket": bucket}
        if region != "us-east-1":  # us-east-1 must NOT receive a LocationConstraint
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**kwargs)
        logger.info("Created bucket s3://%s in %s", bucket, region)


def upload_file(local_path: str | Path, bucket: str = config.S3_BUCKET, key: str = config.S3_RAW_KEY) -> str:
    """Upload a local file to S3 and return its s3:// URI."""
    get_s3_client().upload_file(str(local_path), bucket, key)
    uri = f"s3://{bucket}/{key}"
    logger.info("Uploaded %s -> %s", local_path, uri)
    return uri


def read_csv_boto3(bucket: str = config.S3_BUCKET, key: str = config.S3_RAW_KEY, **read_kwargs) -> pd.DataFrame:
    """Read a CSV from S3 with boto3 (streams the object into memory)."""
    obj = get_s3_client().get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(io.BytesIO(obj["Body"].read()), **read_kwargs)
    logger.info("Loaded s3://%s/%s with boto3: %s rows x %s cols", bucket, key, *df.shape)
    return df


def read_csv_s3fs(bucket: str = config.S3_BUCKET, key: str = config.S3_RAW_KEY, **read_kwargs) -> pd.DataFrame:
    """Read a CSV from S3 with s3fs (pandas understands s3:// URIs directly)."""
    df = pd.read_csv(f"s3://{bucket}/{key}", **read_kwargs)
    logger.info("Loaded s3://%s/%s with s3fs: %s rows x %s cols", bucket, key, *df.shape)
    return df


def write_csv_s3(df: pd.DataFrame, bucket: str = config.S3_BUCKET, key: str = config.S3_PROCESSED_KEY) -> str:
    """Write a DataFrame back to S3 as CSV (used for the cleaned dataset)."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    get_s3_client().put_object(Bucket=bucket, Key=key, Body=buf.getvalue().encode("utf-8"))
    uri = f"s3://{bucket}/{key}"
    logger.info("Wrote %s rows -> %s", len(df), uri)
    return uri


def load_raw_data(source: str = "s3", method: str = "boto3") -> pd.DataFrame:
    """Single entry point used by the pipeline.

    source="s3"    -> read from s3://S3_BUCKET/S3_RAW_KEY
    source="azure" -> read from Azure Blob Storage (AZURE_CONTAINER/AZURE_RAW_BLOB)
    source="local" -> read data/raw/AB_NYC_2019.csv (offline development only)
    """
    if source == "azure":
        from src.azure_utils import read_csv as read_csv_azure

        return read_csv_azure()
    if source == "local":
        df = pd.read_csv(config.LOCAL_RAW_PATH)
        logger.info("Loaded local file %s: %s rows x %s cols", config.LOCAL_RAW_PATH, *df.shape)
        return df
    reader = read_csv_s3fs if method == "s3fs" else read_csv_boto3
    return reader()
