import numpy as np
import pandas as pd
import pytest
from docker import create_pipeline, split_data

# ---------------------

@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "listing_id": [f"{i:04d}" for i in range(1, 11)],
        "snapshot_date": ["2026-03-21"] * 10,
        "latitude": [51.50, 51.51, 51.52, 51.53, 51.54,
                     51.50, 51.51, 51.52, 51.53, 51.54],
        "longitude": [-0.10, -0.11, -0.12, -0.13, -0.14,
                      -0.10, -0.11, -0.12, -0.13, -0.14],
        "accommodates": [2, 4, 2, 5, 3, 1, 4, 2, 6, 3],
        "bathrooms": [1.0, 2.0, np.nan, 2.0, 1.0,
                      1.0, 2.0, 1.0, 3.0, 1.0],
        "bedrooms": [1.0, 2.0, 1.0, np.nan, 2.0,
                     1.0, 2.0, 1.0, 3.0, 2.0],
        "beds": [1.0, 3.0, 1.0, 4.0, 2.0,
                 1.0, 3.0, np.nan, 5.0, 2.0],
        "minimum_nights": [1.0, 2.0, 1.0, 3.0, 2.0,
                           np.nan, 2.0, 1.0, 3.0, 2.0],
        "neighbourhood_cleansed": ["Westminster", "Croydon"] * 5,
        "property_type": ["Entire rental unit", "Private room in home"] * 5,
        "room_type": ["Entire home/apt", "Private room"] * 5,
        "price": [120.0, 200.0, 110.0, 260.0, 150.0,
                  70.0, 210.0, 100.0, 310.0, 145.0]
    })


@pytest.fixture
def trained_pipeline(sample_data):
    X_train, _, y_train, _ = split_data(sample_data)

    pipeline = create_pipeline()
    pipeline.set_params(model__n_estimators=5)
    pipeline.fit(X_train, y_train)

    return pipeline
