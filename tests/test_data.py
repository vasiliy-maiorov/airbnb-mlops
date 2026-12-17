from io import BytesIO
from unittest.mock import MagicMock, patch

from src.data import read_s3_csv


def test_read_s3_csv():
    csv = b"listing_id,price\n001,100\n002,200\n"

    s3 = MagicMock()
    s3.get_object.return_value = {"Body": BytesIO(csv)}

    with patch("src.data.boto3.client", return_value=s3):
        df = read_s3_csv("test-bucket", "test.csv")

    assert df.shape == (2, 2)
    assert df["listing_id"].tolist() == ["001", "002"]
    assert df["price"].tolist() == [100, 200]

    s3.get_object.assert_called_once_with(
        Bucket="test-bucket", Key="test.csv"
    )

