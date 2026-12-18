import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="Airbnb Analytics",
    layout="wide"
)

st.title("Анализ предсказаний Airbnb")
st.caption("Сравнение предсказанных цен на жильё")

colors = {
    "Базовая": "#2563EB",
    "Новая": "#F97316"
}

baseline_file = st.sidebar.file_uploader(
    "Базовая выборка", type="csv"
)

new_file = st.sidebar.file_uploader(
    "Новая выборка", type="csv"
)


def read_predictions(file):
    try:
        df = pd.read_csv(file)
    except (ValueError, UnicodeError):
        st.error(f"Не удалось прочитать {file.name}")
        st.stop()

    if "prediction" not in df.columns:
        st.error("В CSV отсутствует столбец prediction")
        st.stop()

    df["prediction"] = pd.to_numeric(
        df["prediction"], errors="coerce"
    )

    valid = np.isfinite(df["prediction"])
    invalid_count = (~valid).sum()

    if invalid_count > 0:
        st.warning(
            f"{file.name}: пропущено строк — {invalid_count}"
        )

    df = df[valid].copy()

    if df.empty:
        st.error("Нет корректных предсказаний")
        st.stop()

    return df


if baseline_file is None:
    st.info("Загрузите CSV с базовыми предсказаниями")
    st.stop()

baseline = read_predictions(baseline_file)
baseline["sample"] = "Базовая"

df = baseline.copy()

if new_file is not None:
    new = read_predictions(new_file)
    new["sample"] = "Новая"

    df = pd.concat([baseline, new], ignore_index=True)

sample = st.selectbox(
    "Выборка",
    df["sample"].unique()
)

selected = df[df["sample"] == sample]
predictions = selected["prediction"]

delta = None
baseline_mean = baseline["prediction"].mean()

if sample == "Новая" and baseline_mean != 0:
    change = (
        predictions.mean() / baseline_mean - 1
    ) * 100

    delta = f"{change:+.1f}%"

col1, col2, col3, col4 = st.columns(4)

col1.metric("Количество объектов", len(predictions))

col2.metric(
    "Средняя цена",
    f"{predictions.mean():.2f}",
    delta=delta,
    delta_color="off"
)

col3.metric(
    "Медианная цена",
    f"{predictions.median():.2f}"
)

col4.metric(
    "Отрицательные цены",
    f"{(predictions < 0).mean():.1%}"
)

if (predictions < 0).any():
    st.caption(
        "Отрицательные цены связаны с тем, что "
        "линейная регрессия не ограничивает "
        "диапазон предсказаний."
    )

st.subheader("Распределение предсказаний")

fig = px.histogram(
    selected,
    x="prediction",
    color="sample",
    color_discrete_map=colors,
    nbins=40,
    labels={"prediction": "Предсказанная цена"}
)

fig.update_layout(
    showlegend=False,
    yaxis_title="Количество объектов"
)

st.plotly_chart(fig, width="stretch")

st.subheader("Сравнение выборок")

if new_file is not None:
    fig = px.histogram(
        df,
        x="prediction",
        color="sample",
        color_discrete_map=colors,
        barmode="overlay",
        opacity=0.55,
        histnorm="probability",
        nbins=40,
        labels={
            "prediction": "Предсказанная цена",
            "sample": "Выборка"
        }
    )

    fig.update_layout(
        yaxis_title="Доля объектов",
        legend_title_text="Выборка"
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Используются доли объектов, чтобы сравнивать "
        "выборки разного размера."
    )

else:
    st.info("Загрузите новую выборку для сравнения")

fig = px.box(
    df,
    x="sample",
    y="prediction",
    color="sample",
    color_discrete_map=colors,
    labels={
        "sample": "Выборка",
        "prediction": "Предсказанная цена"
    }
)

fig.update_layout(showlegend=False)

st.plotly_chart(fig, width="stretch")

st.subheader("Описательная статистика")

stats = df.groupby("sample")["prediction"].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

stats.columns = [
    "Количество",
    "Среднее",
    "Медиана",
    "Ст. отклонение",
    "Минимум",
    "Максимум"
]

stats.index.name = "Выборка"

st.dataframe(stats.round(2))

with st.expander("Посмотреть предсказания"):
    st.dataframe(
        selected[["prediction"]].round(2)
    )
