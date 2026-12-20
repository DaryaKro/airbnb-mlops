import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from api import app
from docker import save_model

# ------------------------

@pytest.fixture
def client(trained_pipeline, tmp_path, monkeypatch):
    path = tmp_path / 'model.pkl'
    save_model(trained_pipeline, path)
    monkeypatch.setenv('MODEL_PATH', str(path))

    with TestClient(app) as test_client:
        yield test_client


def test_predict(client, sample_data, trained_pipeline):
    payload = sample_data.drop(
        columns=['listing_id', 'snapshot_date', 'price']
    ).iloc[0].to_dict()

    response = client.post('/predict', json=payload)

    assert response.status_code == 200
    expected = trained_pipeline.predict(pd.DataFrame([payload]))[0]
    assert np.isclose(response.json()['predicted_price'], expected)


def test_invalid_request(client):
    response = client.post('/predict', json={'accommodates': 'many'})

    assert response.status_code == 422
