# Курсовой проект ML/DLOps Airbnb MLOps

- Источник: Inside Airbnb, подготовленная выгрузка в S3
- Bucket: `mlops26-course-bucket`
- Key: `prepared/train.csv`
- Endpoint: `https://storage.yandexcloud.net`, регион `ru-central1`
- Локальная копия: `data/train.csv`


## Что реализовано

- `read_s3_csv(bucket, key)` - читает CSV из S3 через boto3
- `read_data(bucket, key, local_path=None)` – пробует S3, при ошибке читает локальный файл и выводит сообщение о переходе