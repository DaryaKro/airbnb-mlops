import numpy as np
from docker import split_data


def test_pipeline(sample_data, trained_pipeline):
    X_train, X_test, _, _ = split_data(sample_data)
    X_test = X_test.copy()
    X_test.loc[X_test.index[0], 'bathrooms'] = np.nan
    X_test.loc[X_test.index[0], 'neighbourhood_cleansed'] = 'New district'

    preprocessor = trained_pipeline.named_steps['preprocessor']
    prepared = preprocessor.transform(X_test)

    assert prepared.shape[0] == len(X_test)
    assert np.isfinite(prepared).all()

    numeric_columns = preprocessor.transformers_[0][2]
    medians = X_train[numeric_columns].median().to_numpy()
    np.testing.assert_allclose(
        preprocessor.named_transformers_['num'].statistics_, medians
    )

    predictions = trained_pipeline.predict(X_test)
    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()
