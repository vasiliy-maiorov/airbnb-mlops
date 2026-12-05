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

## Обучение модели

Для обучения используется LinearRegression с предобработкой
через Pipeline и ColumnTransformer.

Локальный запуск:

```bash
pip install -r requirements.txt
python -m src.train
```

## Docker Batch

Перед запуском необходимо создать файл .env на основе
.env.example и заполнить ключи доступа к S3.

Сборка образа:

```bash
docker build -f Dockerfile.train -t airbnb-train .
```

Создание volume:

```bash
docker volume create airbnb-models
```

Запуск обучения:

```bash
docker run --rm \
  --env-file .env \
  -e MODEL_PATH=/artifacts/model.pkl \
  -v airbnb-models:/artifacts \
  airbnb-train
```

Модель сохраняется в volume airbnb-models.

## Метрики модели

| MAE | RMSE | R2 |
|---|---|---|
| 106.6567 | 284.3056 | 0.2032 |
