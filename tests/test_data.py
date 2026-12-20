from io import BytesIO
from unittest.mock import Mock
import pandas as pd
import docker


def test_read_s3_csv(sample_data, monkeypatch):
    fake_s3 = Mock()
    fake_s3.get_object.return_value = {
        'Body': BytesIO(sample_data.to_csv(index=False).encode())
    }

    monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'test-id')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'test-key')
    monkeypatch.setattr(docker.boto3, 'client', Mock(return_value=fake_s3))

    result = docker.read_s3_csv('test-bucket', 'test.csv')

    fake_s3.get_object.assert_called_once_with(
        Bucket='test-bucket', Key='test.csv'
    )
    pd.testing.assert_frame_equal(result, sample_data)


def test_split_data(sample_data):
    X_train, X_test, y_train, y_test = docker.split_data(sample_data)

    assert X_train.shape == (8, 10)
    assert X_test.shape == (2, 10)
    assert len(y_train) == 8
    assert len(y_test) == 2
    assert 'price' not in X_train.columns
    assert set(X_train.index).isdisjoint(X_test.index)
