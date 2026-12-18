# Airbnb MLOps

Учебный проект по курсу MLOps
Задача проекта: прогнозирование стоимости жилья Airbnb в Лондоне

## Данные

Данные Airbnb загружаются из S3

- Bucket: `mlops26-course-bucket`
- Key: `prepared/train.csv`
- 
## Настройка S3

Создайте файл `.env` на основе `.env.example`

Переменные окружения:

- AWS_ACCESS_KEY_ID
- AWS_SECRET_ACCESS_KEY
- S3_ENDPOINT_URL
- S3_BUCKET
- S3_KEY
- 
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
через Pipeline и ColumnTransformer

Локальный запуск:

```bash
pip install -r requirements.txt
python -m src.train
```

## Docker Batch

Перед запуском необходимо создать файл .env на основе
.env.example и заполнить ключи доступа к S3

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

Модель сохраняется в volume airbnb-models

## Метрики модели

| MAE | RMSE | R2 |
|---|---|---|
| 106.6567 | 284.3056 | 0.2032 |

## FastAPI и Docker Compose

Для получения прогнозов используется FastAPI
Модель загружается при запуске сервиса

Запуск всего проекта:

```bash
docker compose up --build
```

Сначала запускается контейнер train, который загружает
данные из S3, обучает модель и сохраняет её в общий volume

После успешного завершения обучения запускается контейнер api

Документация API: http://localhost:8000/docs

Эндпоинт для прогнозирования: POST /predict

Пример входных данных:

```json
{
  "latitude": 48.8566,
  "longitude": 2.3522,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Louvre",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
```

Пример ответа:

```json
{
  "prediction": 397.7735421676989
}
```

Остановка проекта:

```bash
docker compose down
```

## MLflow

В ноутбуке `03_mlflow.ipynb` проведено три эксперимента:

- LinearRegression
- RandomForestRegressor (100 деревьев, max_depth=10)
- RandomForestRegressor (200 деревьев, max_depth=20)

Данные разделены на train, validation и test в соотношении 60/20/20

С помощью MLflow сохраняются гиперпараметры, метрики и обученные Pipeline
Модели сравниваются по MAE, RMSE и R2
Лучшая модель выбирается по MAE на валидационной выборке

Для запуска экспериментов необходимо выполнить все ячейки `03_mlflow.ipynb`

## Тестирование

Для тестирования используется pytest

Тесты находятся в папке `tests/`:

- test_data.py - загрузка данных из S3
- test_pipeline.py - предобработка и предсказания
- test_serialization.py - сохранение и загрузка модели
- test_api.py - проверка POST /predict

Для тестирования используются небольшие наборы данных и mock-объекты
Доступ к S3 и запуск Docker не требуются

Запуск тестов:

```bash
pytest -v
```

Все 4 теста успешно проходят

## CI

Для автоматического тестирования используется GitHub Actions

Workflow находится в `.github/workflows/tests.yml`
При каждом push и pull request устанавливается Python 3.11,
необходимые зависимости и запускается pytest

Результаты тестирования доступны во вкладке Actions на GitHub

## Streamlit

Приложение для анализа предсказаний модели: загрузка CSV, описательная статистика, визуализация распределений и сравнение двух выборок

Подготовка данных и предсказаний:

```bash
python -m src.train
python -c "from pathlib import Path; from src.data import load_data; Path('data').mkdir(exist_ok=True); load_data().to_csv('data/train.csv', index=False)"
python -m src.prepare_predictions
```

Запуск:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
streamlit run app.py
```

Загрузите `baseline.csv` и `new.csv` из `data/predictions/` или другие CSV со столбцом `prediction`

## Bootstrap

В ноутбуке `04_bootstrap.ipynb` проведено статистическое
сравнение Linear Regression и Random Forest по MAE

Использован парный bootstrap (10000 итераций)

- Разница MAE: 2.41
- 95% доверительный интервал: [-11.31, 13.99]
- p-value: 0.6954

Статистически значимых различий по MAE не обнаружено
