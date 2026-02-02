"""
Churn Prediction API — предсказание оттока клиентов по сырым признакам.
Модель загружается один раз при старте (lifespan).
Кастомный TotalChargesCleaner должен быть определён здесь для корректной десериализации .pkl.
"""
from contextlib import asynccontextmanager
from pathlib import Path
import sys

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, TransformerMixin


class TotalChargesCleaner(BaseEstimator, TransformerMixin):
    """
    Трансформер для TotalCharges: строка -> число, NaN -> медиана,
    флаг TotalCharges_is_na, avg_charge_per_month. Удаляет customerID.
    """

    def __init__(self, fill_value=None, add_na_flag=True, add_avg_charge=True):
        self.fill_value = fill_value
        self.add_na_flag = add_na_flag
        self.add_avg_charge = add_avg_charge
        self._median = None

    def fit(self, X, y=None):
        X = X.copy()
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


MODEL_PATH = Path(__file__).resolve().parent / "churn_pipeline.pkl"
pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загрузка модели в память при старте приложения."""
    global pipeline
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Артефакт модели не найден: {MODEL_PATH}")
    # В .pkl класс сохранён из __main__; при запуске через uvicorn __main__ — это uvicorn
    sys.modules["__main__"].TotalChargesCleaner = TotalChargesCleaner
    pipeline = joblib.load(MODEL_PATH)
    yield
    pipeline = None


app = FastAPI(
    title="Churn Prediction API",
    description="Предсказание вероятности оттока клиента телеком-оператора",
    lifespan=lifespan,
)


# --- Схема входа: сырые признаки, как в Telco-Customer-Churn (без Churn) ---
class PredictRequest(BaseModel):
    gender: str = Field(..., description="Пол: Male / Female")
    SeniorCitizen: int = Field(..., ge=0, le=1, description="Пенсионер: 0 или 1")
    Partner: str = Field(..., description="Партнёр: Yes / No")
    Dependents: str = Field(..., description="Иждивенцы: Yes / No")
    tenure: int = Field(..., ge=0, description="Месяцев пользования услугами")
    PhoneService: str = Field(..., description="Телефон: Yes / No")
    MultipleLines: str = Field(
        ..., description="Несколько линий: Yes / No / No phone service"
    )
    InternetService: str = Field(
        ..., description="Интернет: DSL / Fiber optic / No"
    )
    OnlineSecurity: str = Field(
        ..., description="Онлайн-безопасность: Yes / No / No internet service"
    )
    OnlineBackup: str = Field(
        ..., description="Онлайн-бэкап: Yes / No / No internet service"
    )
    DeviceProtection: str = Field(
        ..., description="Защита устройств: Yes / No / No internet service"
    )
    TechSupport: str = Field(
        ..., description="Техподдержка: Yes / No / No internet service"
    )
    StreamingTV: str = Field(
        ..., description="ТВ: Yes / No / No internet service"
    )
    StreamingMovies: str = Field(
        ..., description="Фильмы: Yes / No / No internet service"
    )
    Contract: str = Field(
        ..., description="Контракт: Month-to-month / One year / Two years"
    )
    PaperlessBilling: str = Field(..., description="Безбумажный биллинг: Yes / No")
    PaymentMethod: str = Field(
        ...,
        description="Оплата: Electronic check / Mailed check / Bank transfer / Credit card",
    )
    MonthlyCharges: float = Field(..., ge=0, description="Ежемесячные платежи")
    TotalCharges: str | float = Field(
        ..., description="Общая сумма за период (строка или число)"
    )
    customerID: str | None = Field(None, description="ID клиента (опционально)")


class PredictResponse(BaseModel):
    prediction: int = Field(..., description="Класс: 0 — остаётся, 1 — отток")
    probability: float = Field(
        ..., ge=0, le=1, description="Вероятность оттока (класс 1)"
    )


def request_to_dataframe(req: PredictRequest) -> pd.DataFrame:
    """Один запрос -> одна строка DataFrame в формате, ожидаемом пайплайном."""
    row = {
        "gender": req.gender,
        "SeniorCitizen": req.SeniorCitizen,
        "Partner": req.Partner,
        "Dependents": req.Dependents,
        "tenure": req.tenure,
        "PhoneService": req.PhoneService,
        "MultipleLines": req.MultipleLines,
        "InternetService": req.InternetService,
        "OnlineSecurity": req.OnlineSecurity,
        "OnlineBackup": req.OnlineBackup,
        "DeviceProtection": req.DeviceProtection,
        "TechSupport": req.TechSupport,
        "StreamingTV": req.StreamingTV,
        "StreamingMovies": req.StreamingMovies,
        "Contract": req.Contract,
        "PaperlessBilling": req.PaperlessBilling,
        "PaymentMethod": req.PaymentMethod,
        "MonthlyCharges": req.MonthlyCharges,
        "TotalCharges": str(req.TotalCharges) if req.TotalCharges != "" else "0",
    }
    if req.customerID is not None:
        row["customerID"] = req.customerID
    return pd.DataFrame([row])


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Предсказание оттока по одному клиенту."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    try:
        X = request_to_dataframe(request)
        pred = pipeline.predict(X)
        proba = pipeline.predict_proba(X)[:, 1]
        return PredictResponse(
            prediction=int(pred[0]),
            probability=float(proba[0]),
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Ошибка предсказания: {e!s}") from e


@app.get("/")
def root() -> dict:
    """Корневой маршрут — ссылки на API."""
    return {
        "service": "Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
    }


@app.get("/health")
def health() -> dict:
    """Проверка готовности сервиса и наличия модели."""
    return {
        "status": "ok",
        "model_loaded": pipeline is not None,
    }
