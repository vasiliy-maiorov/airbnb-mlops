from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from src.api import app


def test_predict(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    model_path.touch()

    monkeypatch.setenv("MODEL_PATH", str(model_path))

    model = MagicMock()
    model.predict.return_value = np.array([150.0])

    data = {
        "latitude": 48.8566,
        "longitude": 2.3522,
        "accommodates": 2,
        "bathrooms": 1,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Louvre",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }

    with patch("src.api.pickle.load", return_value=model):
        with TestClient(app) as client:
            response = client.post("/predict", json=data)

    assert response.status_code == 200
    assert response.json() == {"prediction": 150.0}
    model.predict.assert_called_once()
