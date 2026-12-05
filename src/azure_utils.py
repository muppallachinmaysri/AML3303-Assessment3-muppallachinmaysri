"""Helpers to move the Airbnb dataset in and out of Azure Blob Storage.

Azure Blob Storage is used as the cloud data store (approved alternative to
AWS S3 for this assessment). Authentication uses the storage account's
connection string, read from the AZURE_STORAGE_CONNECTION_STRING variable in
`.env` — never hard-code it in this repository.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
from azure.core.exceptions import ResourceExistsError
from azure.storage.blob import BlobServiceClient

from src import config

logger = logging.getLogger(__name__)


def get_blob_service() -> BlobServiceClient:
    if not config.AZURE_CONNECTION_STRING:
        raise SystemExit(
            "AZURE_STORAGE_CONNECTION_STRING is empty. Copy it from the Azure portal "
            "(Storage account -> Security + networking -> Access keys) into your .env file."
        )
    return BlobServiceClient.from_connection_string(config.AZURE_CONNECTION_STRING)


def blob_uri(container: str = config.AZURE_CONTAINER, blob: str = config.AZURE_RAW_BLOB) -> str:
    account = get_blob_service().account_name
    return f"https://{account}.blob.core.windows.net/{container}/{blob}"


def create_container_if_missing(container: str = config.AZURE_CONTAINER) -> None:
    """Create the container (Azure's equivalent of an S3 bucket) if needed."""
    try:
        get_blob_service().create_container(container)
        logger.info("Created container '%s'", container)
    except ResourceExistsError:
        logger.info("Container '%s' already exists", container)


def upload_file(local_path: str | Path, container: str = config.AZURE_CONTAINER,
                blob: str = config.AZURE_RAW_BLOB) -> str:
    """Upload a local file to Azure Blob Storage and return its URL."""
    client = get_blob_service().get_blob_client(container=container, blob=blob)
    with open(local_path, "rb") as fh:
        client.upload_blob(fh, overwrite=True)
    uri = blob_uri(container, blob)
    logger.info("Uploaded %s -> %s", local_path, uri)
    return uri


def read_csv(container: str = config.AZURE_CONTAINER, blob: str = config.AZURE_RAW_BLOB,
             **read_kwargs) -> pd.DataFrame:
    """Download a CSV blob into memory and load it with pandas."""
    client = get_blob_service().get_blob_client(container=container, blob=blob)
    data = client.download_blob().readall()
    df = pd.read_csv(io.BytesIO(data), **read_kwargs)
    logger.info("Loaded %s/%s from Azure Blob Storage: %s rows x %s cols", container, blob, *df.shape)
    return df


def write_csv(df: pd.DataFrame, container: str = config.AZURE_CONTAINER,
              blob: str = config.AZURE_PROCESSED_BLOB) -> str:
    """Write a DataFrame back to Azure Blob Storage as CSV."""
    client = get_blob_service().get_blob_client(container=container, blob=blob)
    client.upload_blob(df.to_csv(index=False).encode("utf-8"), overwrite=True)
    uri = blob_uri(container, blob)
    logger.info("Wrote %s rows -> %s", len(df), uri)
    return uri
