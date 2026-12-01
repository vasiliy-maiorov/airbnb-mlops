# Airbnb MLOps

Учебный проект по курсу MLOps

## Данные

Данные Airbnb загружаются из S3

- Bucket: `mlops26-course-bucket`
- Key: `prepared/train.csv`

## Установка библиотек

```bash
pip install pandas boto3 jupyterlab ipykernel
```

## Среда разработки

Python 3.11, Anaconda, JupyterLab

## Описание

В ноутбуке `01_read_data.ipynb` реализованы две функции:

- `read_s3_csv()` — загрузка данных из S3
- `read_data()` — загрузка данных из S3 или локального файла при ошибке

