import pickle
import numpy as np
from docker import save_model, split_data


def test_save_and_load(sample_data, trained_pipeline, tmp_path):
    _, X_test, _, _ = split_data(sample_data)
    before = trained_pipeline.predict(X_test)

    path = tmp_path / 'model.pkl'
    save_model(trained_pipeline, path)

    with path.open('rb') as file:
        loaded = pickle.load(file)

    after = loaded.predict(X_test)
    np.testing.assert_allclose(before, after)
