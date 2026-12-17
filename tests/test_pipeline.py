import numpy as np
import pandas as pd

from src.pipeline import build_pipeline


def test_pipeline():
    X_train = pd.DataFrame({
        "accommodates": [2, 4, 3, 5],
        "bedrooms": [1, 2, np.nan, 3],
        "room_type": ["Private room", "Entire home/apt",
                      "Private room", "Entire home/apt"]
    })

    y_train = [100, 200, 150, 250]

    X_test = pd.DataFrame({
        "accommodates": [2, 3],
        "bedrooms": [np.nan, 2],
        "room_type": ["Private room", "Hotel room"]
    })

    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)

    X_transformed = pipeline.named_steps["preprocessor"].transform(X_test)
    predictions = pipeline.predict(X_test)

    assert X_transformed.shape == (2, 4)
    assert not np.isnan(X_transformed).any()
    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()
