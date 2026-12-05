import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: int | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv("MODEL_PATH", "artifacts/model.pkl")

    with open(model_path, "rb") as f:
        app.state.model = pickle.load(f)

    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing):
    X = pd.DataFrame([listing.model_dump()])

    prediction = app.state.model.predict(X)[0]

    return {"prediction": float(prediction)}
