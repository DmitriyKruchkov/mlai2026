from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from features import APP_FEATURES, parse_cars

@st.cache_resource
def load_bundle():
    with Path(__file__).with_name("model.pickle").open("rb") as file:
        return pickle.load(file)

st.set_page_config(page_title="Оценка стоимости автомобиля")
st.title("Оценка стоимости автомобиля")
bundle = load_bundle()
model = bundle["model"]
prices, inference, weights = st.tabs(["Данные", "Прогноз", "Коэффициенты"])

with prices:
    eda = bundle["eda"]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(eda["selling_price"], bins=35)
    ax.set(xlabel="Цена, INR", ylabel="Количество автомобилей", yscale="log")
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Медианная цена по году выпуска")
    st.line_chart(eda.groupby("year")["selling_price"].median())

with inference:
    st.caption("Используйте формат столбцов из примера. Каждая строка — один автомобиль.")
    st.download_button(
        "Скачать пример CSV", bundle["example"].to_csv(index=False),
        file_name="example.csv", mime="text/csv",
    )
    uploaded = st.file_uploader("Загрузить CSV", type="csv")
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded)
            missing = sorted(set(APP_FEATURES) - set(frame.columns))
            if missing:
                raise ValueError(f"Не найдены столбцы CSV ({', '.join(missing)}).")
            if frame.empty:
                raise ValueError("Добавьте в CSV хотя бы одну строку.")
            x = parse_cars(frame[APP_FEATURES])
            result = frame.assign(predicted_price_INR=model.predict(x).round(2))
        except ValueError as error:
            st.error(str(error))
        else:
            if result["predicted_price_INR"].lt(0).any():
                st.warning("Для части строк модель вернула отрицательную цену. Проверьте исходные признаки.")
            st.dataframe(result)
            st.download_button(
                "Скачать прогнозы", result.to_csv(index=False),
                file_name="predictions.csv", mime="text/csv",
            )

with weights:
    names = model.named_steps["prep"].get_feature_names_out()
    coefficients = pd.Series(model.named_steps["model"].coef_, index=names, name="Коэффициент")
    top = coefficients.sort_values(key=lambda s: s.abs(), ascending=False).head(15).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top, color=["#a94127" if v < 0 else "#216b9b" for v in top])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент модели")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Числовые признаки стандартизованы. Коэффициенты OHE выражают сдвиг относительно опорной категории.")
    with st.expander("Все коэффициенты"):
        st.dataframe(coefficients.to_frame())
