import os
import boto3
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def read_s3_csv(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name="ru-central1"
    )

    response = s3.get_object(Bucket=bucket, Key=key)

    return pd.read_csv(response["Body"], dtype={"listing_id": str})


def load_data():
    return read_s3_csv(
        os.getenv("S3_BUCKET"),
        os.getenv("S3_KEY")
    )
