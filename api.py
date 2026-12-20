import os
import pickle
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: Optional[float]
    bedrooms: Optional[float]
    beds: Optional[float]
    minimum_nights: Optional[float]
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

@asynccontextmanager
async def lifespan(app):
    model_path = os.getenv('MODEL_PATH', 'models/model.pkl')

    with open(model_path, 'rb') as file:
        app.state.pipeline = pickle.load(file)

    yield


app = FastAPI(lifespan=lifespan)

# Получаем предсказание
@app.post('/predict')
def predict(listing: Listing):
    df = pd.DataFrame([listing.model_dump()])

    prediction = app.state.pipeline.predict(df)[0]

    return {'predicted_price': float(prediction)}