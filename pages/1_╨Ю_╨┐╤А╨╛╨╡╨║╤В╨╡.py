"""Страница «О проекте» — информация о модели и данных."""
import streamlit as st

st.set_page_config(page_title="О проекте | Churn Prediction", page_icon="📊")
st.title("О проекте")
st.markdown("---")

st.header("Задача")
st.write(
    "**Churn Prediction** — предсказание риска оттока клиентов телеком-оператора. "
    "Бинарная классификация: остаётся клиент (0) или уходит к конкурентам (1)."
)

st.header("Модель")
st.write(
    "- **Алгоритм:** CatBoostClassifier в sklearn Pipeline  \n"
    "- **Предобработка:** TotalChargesCleaner → ColumnTransformer (StandardScaler + OneHotEncoder)  \n"
    "- **Метрика обучения:** ROC-AUC"
)

st.header("Данные")
st.write("Датасет **Telco Customer Churn** (Kaggle), ~7k клиентов, 21 признак.")

with st.expander("Признаки модели"):
    st.markdown("""
| Признак | Тип | Описание |
|---------|-----|----------|
| gender | категория | Пол (Male/Female) |
| SeniorCitizen | бинарный | Пенсионер (0/1) |
| Partner | категория | Партнёр (Yes/No) |
| Dependents | категория | Иждивенцы (Yes/No) |
| tenure | число | Месяцев в компании |
| PhoneService | категория | Телефон (Yes/No) |
| MultipleLines | категория | Несколько линий (Yes/No/No phone service) |
| InternetService | категория | Интернет (DSL/Fiber optic/No) |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | категория | Yes/No/No internet service |
| Contract | категория | Month-to-month / One year / Two year |
| PaperlessBilling | категория | Yes/No |
| PaymentMethod | категория | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) |
| MonthlyCharges | число | Ежемесячные платежи |
| TotalCharges | число | Общая сумма платежей |
    """)

st.markdown("---")
st.caption("Источник: [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)")
