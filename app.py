"""
Churn Prediction — Streamlit-интерфейс для прогноза оттока клиентов телеком-оператора.
Модель: CatBoostClassifier в sklearn Pipeline (TotalChargesCleaner → ColumnTransformer → CatBoost).
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator, TransformerMixin

# Совместимость CatBoost с scikit-learn 1.6+: у CatBoost нет __sklearn_tags__
try:
    from catboost import CatBoostClassifier
    if not hasattr(CatBoostClassifier, "__sklearn_tags__"):
        def _catboost_sklearn_tags(self):
            return {}
        CatBoostClassifier.__sklearn_tags__ = _catboost_sklearn_tags
except ImportError:
    pass

# --- Константы ---
MODEL_PATH = Path(__file__).resolve().parent / "churn_pipeline.pkl"

# Значения категориальных признаков (точно как в обучении)
GENDER_OPTIONS = ["Female", "Male"]
YES_NO = ["No", "Yes"]
MULTIPLE_LINES = ["No", "Yes", "No phone service"]
INTERNET_SERVICE = ["DSL", "Fiber optic", "No"]
YES_NO_NO_INTERNET = ["No", "Yes", "No internet service"]
CONTRACT = ["Month-to-month", "One year", "Two year"]
PAYMENT_METHOD = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


class TotalChargesCleaner(BaseEstimator, TransformerMixin):
    """Трансформер для TotalCharges. Должен быть доступен при десериализации .pkl."""

    def __init__(self, fill_value=None, add_na_flag=True, add_avg_charge=True):
        self.fill_value = fill_value
        self.add_na_flag = add_na_flag
        self.add_avg_charge = add_avg_charge
        self._median = None

    def fit(self, X, y=None):
        tc = pd.to_numeric(X["TotalCharges"], errors="coerce")
        if self.fill_value is None:
            self._median = tc.median()
        return self

    def transform(self, X):
        X = X.copy()
        if "customerID" in X.columns:
            X = X.drop(columns=["customerID"])
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
        fill_val = self.fill_value if self.fill_value is not None else self._median
        if self.add_na_flag:
            X["TotalCharges_is_na"] = X["TotalCharges"].isna().astype(int)
        X["TotalCharges"] = X["TotalCharges"].fillna(fill_val if pd.notna(fill_val) else 0)
        if self.add_avg_charge:
            X["avg_charge_per_month"] = X["TotalCharges"] / (X["tenure"] + 1)
        X = X.drop(columns=["TotalCharges"])
        return X


@st.cache_resource
def load_pipeline():
    """Загрузка пайплайна с моделью. Кэшируем — модель не меняется в runtime."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")
    # joblib ищет TotalChargesCleaner в __main__ при десериализации .pkl
    import __main__
    __main__.TotalChargesCleaner = TotalChargesCleaner
    return joblib.load(MODEL_PATH)


def build_sidebar_form():
    """Форма ввода признаков в сайдбаре."""
    st.sidebar.header("Параметры клиента")

    with st.sidebar.form(key="churn_form"):
        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Пол", GENDER_OPTIONS, key="gender")
            SeniorCitizen = st.selectbox("Пенсионер", [0, 1], format_func=lambda x: "Да" if x == 1 else "Нет", key="senior")
            Partner = st.selectbox("Партнёр", YES_NO, key="partner")
            Dependents = st.selectbox("Иждивенцы", YES_NO, key="dependents")
            tenure = st.slider("Месяцев в компании", 0, 72, 12, key="tenure")
            PhoneService = st.selectbox("Телефон", YES_NO, key="phone")
            MultipleLines = st.selectbox("Несколько линий", MULTIPLE_LINES, key="lines")
            InternetService = st.selectbox("Интернет", INTERNET_SERVICE, key="internet")

        with col2:
            OnlineSecurity = st.selectbox("Онлайн-безопасность", YES_NO_NO_INTERNET, key="security")
            OnlineBackup = st.selectbox("Онлайн-бэкап", YES_NO_NO_INTERNET, key="backup")
            DeviceProtection = st.selectbox("Защита устройств", YES_NO_NO_INTERNET, key="device")
            TechSupport = st.selectbox("Техподдержка", YES_NO_NO_INTERNET, key="tech")
            StreamingTV = st.selectbox("Стриминг ТВ", YES_NO_NO_INTERNET, key="tv")
            StreamingMovies = st.selectbox("Стриминг фильмов", YES_NO_NO_INTERNET, key="movies")
            Contract = st.selectbox("Тип контракта", CONTRACT, key="contract")
            PaperlessBilling = st.selectbox("Безбумажный биллинг", YES_NO, key="paperless")
            PaymentMethod = st.selectbox("Способ оплаты", PAYMENT_METHOD, key="payment")

        MonthlyCharges = st.number_input(
            "Ежемесячные платежи ($)", min_value=0.0, max_value=150.0, value=64.0, step=5.0, key="monthly"
        )
        TotalCharges = st.number_input(
            "Общая сумма платежей ($)", min_value=0.0, max_value=10000.0, value=500.0, step=50.0, key="total"
        )

        submitted = st.form_submit_button("Сделать прогноз")

    if submitted:
        return {
            "gender": gender,
            "SeniorCitizen": SeniorCitizen,
            "Partner": Partner,
            "Dependents": Dependents,
            "tenure": tenure,
            "PhoneService": PhoneService,
            "MultipleLines": MultipleLines,
            "InternetService": InternetService,
            "OnlineSecurity": OnlineSecurity,
            "OnlineBackup": OnlineBackup,
            "DeviceProtection": DeviceProtection,
            "TechSupport": TechSupport,
            "StreamingTV": StreamingTV,
            "StreamingMovies": StreamingMovies,
            "Contract": Contract,
            "PaperlessBilling": PaperlessBilling,
            "PaymentMethod": PaymentMethod,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": str(TotalCharges),  # pipeline ожидает строку
        }
    return None


def input_to_dataframe(data: dict) -> pd.DataFrame:
    """Словарь вводных данных → одна строка DataFrame."""
    return pd.DataFrame([data])


def render_prediction_result(prediction: int, probability: float):
    """Отображение результата прогноза в основной области."""
    if prediction == 1:
        st.error("⚠️ Высокий риск оттока")
        st.metric("Вероятность ухода клиента", f"{probability:.1%}")
    else:
        st.success("✅ Низкий риск оттока")
        st.metric("Вероятность ухода клиента", f"{probability:.1%}")

    with st.expander("Детали прогноза"):
        st.write("**Вероятность классов:**")
        st.write(f"- Остаётся (0): {(1 - probability):.2%}")
        st.write(f"- Уходит (1): {probability:.2%}")
        st.info(
            "Модель обучена на данных Telco Customer Churn. "
            "Порог классификации по умолчанию: 0.5. При вероятности > 0.5 — прогноз «отток»."
        )


def main():
    st.set_page_config(
        page_title="Churn Prediction",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Прогноз оттока клиентов")
    st.caption("Предсказание риска ухода клиента телеком-оператора на основе ML-модели CatBoost")

    pipeline = load_pipeline()

    form_data = build_sidebar_form()

    if form_data is not None:
        with st.spinner("Выполняю прогноз..."):
            X = input_to_dataframe(form_data)
            pred = pipeline.predict(X)
            proba = pipeline.predict_proba(X)[:, 1]

        prediction = int(pred[0])
        probability = float(proba[0])

        render_prediction_result(prediction, probability)
    else:
        st.info("Заполните форму в сайдбаре и нажмите «Сделать прогноз».")


if __name__ == "__main__":
    main()
