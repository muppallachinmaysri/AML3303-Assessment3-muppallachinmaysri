"""Step 1 (Azure) — upload the raw Airbnb CSV to Azure Blob Storage.

Usage:
    python -m src.upload_to_azure --file data/raw/AB_NYC_2019.csv
"""
import argparse
import logging

from src import config
from src.azure_utils import create_container_if_missing, read_csv, upload_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload the raw dataset to Azure Blob Storage")
    parser.add_argument("--file", default=str(config.LOCAL_RAW_PATH), help="local CSV to upload")
    parser.add_argument("--container", default=config.AZURE_CONTAINER)
    parser.add_argument("--blob", default=config.AZURE_RAW_BLOB)
    args = parser.parse_args()

    create_container_if_missing(args.container)
    uri = upload_file(args.file, args.container, args.blob)

    # Sanity check: read it straight back from Azure
    df = read_csv(args.container, args.blob, nrows=5)
    print(f"\nUpload verified at {uri}. First rows read back from Azure:\n{df}")


if __name__ == "__main__":
    main()
