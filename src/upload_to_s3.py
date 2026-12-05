"""Step 1 — upload the raw Airbnb CSV to S3.

Usage:
    python -m src.upload_to_s3 --file data/raw/AB_NYC_2019.csv
"""
import argparse
import logging

from src import config
from src.s3_utils import create_bucket_if_missing, read_csv_boto3, upload_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload the raw dataset to S3")
    parser.add_argument("--file", default=str(config.LOCAL_RAW_PATH), help="local CSV to upload")
    parser.add_argument("--bucket", default=config.S3_BUCKET)
    parser.add_argument("--key", default=config.S3_RAW_KEY)
    args = parser.parse_args()

    create_bucket_if_missing(args.bucket)
    uri = upload_file(args.file, args.bucket, args.key)

    # Sanity check: read it straight back from S3
    df = read_csv_boto3(args.bucket, args.key, nrows=5)
    print(f"\nUpload verified at {uri}. First rows read back from S3:\n{df}")


if __name__ == "__main__":
    main()
