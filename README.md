# Курсовой проект ML/DLOps Airbnb MLOps

- Источник: Inside Airbnb, подготовленная выгрузка в S3
- Bucket: `mlops26-course-bucket`
- Key: `prepared/train.csv`
- Endpoint: `https://storage.yandexcloud.net`, регион `ru-central1`
- Локальная копия: `data/train.csv`


## Что реализовано

- `read_s3_csv(bucket, key)` - читает CSV из S3 через boto3
- `read_data(bucket, key, local_path=None)` – пробует S3, при ошибке читает локальный файл и выводит сообщение о переходе


## Запуск Docker

Для запуска проекта нужно добавить ключи S3 в файл `.env` и выполнить `docker compose up --build`
Сначала обучается и сохраняется модель, затем запускается API

## Проверка API

Открыть http://localhost:8000/docs и выбирать POST /predict.

Пример:

```json
{
  "latitude": 51.51412,
  "longitude": -0.17681,
  "accommodates": 5,
  "bathrooms": 1,
  "bedrooms": 3,
  "beds": 3,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Westminster",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
```