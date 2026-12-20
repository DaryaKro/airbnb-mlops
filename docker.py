import os
import pickle
from pathlib import Path
import boto3
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------

NUMERIC_FEATURES = [
    'latitude', 
    'longitude', 
    'accommodates', 
    'bathrooms',
    'bedrooms', 
    'beds', 
    'minimum_nights'
]

CATEGORICAL_FEATURES = [
    'neighbourhood_cleansed', 
    'property_type', 
    'room_type'
]

def read_s3_csv(bucket, key):
    if not os.getenv('AWS_ACCESS_KEY_ID') or not os.getenv('AWS_SECRET_ACCESS_KEY'):
        raise ValueError('Не настроены ключи S3 в переменных окружения')

    s3 = boto3.client(
        's3',
        endpoint_url = os.getenv('S3_ENDPOINT_URL', 'https://storage.yandexcloud.net'),
        region_name = os.getenv('AWS_DEFAULT_REGION', 'ru-central1'),
        aws_access_key_id = os.environ['AWS_ACCESS_KEY_ID'],
        aws_secret_access_key = os.environ['AWS_SECRET_ACCESS_KEY']
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response['Body'], dtype={'listing_id': str})


def split_data(df):
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df['price']
    return train_test_split(X, y, test_size=0.2, random_state=42)


def create_pipeline():
    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), NUMERIC_FEATURES),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
         CATEGORICAL_FEATURES)
    ])
    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(n_estimators=100, random_state=42))
    ])


def calculate_metrics(y_test, y_pred):
    return {
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred)
    }


def save_model(pipeline, model_path):
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as file:
        pickle.dump(pipeline, file)
    print('Pipeline сохранён:', path)


def main():
    df = read_s3_csv(
        os.getenv('S3_BUCKET', 'mlops26-course-bucket'),
        os.getenv('S3_KEY', 'prepared/train.csv')
    )
    print(df.shape)

    X_train, X_test, y_train, y_test = split_data(df)
    pipeline = create_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    for name, value in calculate_metrics(y_test, y_pred).items():
        print(f'{name}: {value:.4f}')

    save_model(pipeline, os.getenv('MODEL_PATH', 'models/model.pkl'))
    print('Обучение завершено')


# -----------------------

if __name__ == '__main__':
    main()
