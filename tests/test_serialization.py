import pickle
import numpy as np
import pandas as pd

from src.pipeline import build_pipeline


def test_serialization(tmp_path):
    X = pd.DataFrame({
        "accommodates": [2, 4, 3, 5],
        "bedrooms": [1, 2, 1, 3],
        "room_type": ["Private room", "Entire home/apt",
                      "Private room", "Entire home/apt"]
    })

    y = [100, 200, 150, 250]

    pipeline = build_pipeline(X)
    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    with open(model_path, "rb") as f:
        loaded_pipeline = pickle.load(f)

    loaded_predictions = loaded_pipeline.predict(X)

    np.testing.assert_allclose(predictions, loaded_predictions)
