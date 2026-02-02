# Telco Customer Churn

**Источник данных:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Предсказание риска оттока клиентов телеком-оператора: веб-интерфейс (Streamlit) и REST API (FastAPI).

---

## Задача

**Бизнес-проблема:** предсказать вероятность оттока (churn) клиентов — уйдут ли они к конкурентам или останутся.

**Почему это важно:**
- удержание текущих клиентов обычно дешевле, чем привлечение новых;
- модель выявляет клиентов с высоким риском оттока;
- можно запускать таргетированные retention-кампании.

**Тип задачи:** бинарная классификация (Churn: Yes / No).  
**Метрика:** ROC-AUC (устойчива к дисбалансу классов).

---

## Данные

| Файл | Описание |
|------|----------|
| `data/Telco-Customer-Churn.csv` | ~7043 записей, 21 признак (демография, услуги, контракт, платежи). |

Целевая переменная: **Churn** (Yes / No). Классы несбалансированы (~26% Yes, ~74% No).

---

## Структура проекта

```
├── app.py                 # Точка входа Streamlit (прогноз в браузере)
├── main.ipynb             # EDA, пайплайн, обучение CatBoost
├── churn_pipeline.pkl     # Обученный пайплайн (для Streamlit)
├── data/
│   └── Telco-Customer-Churn.csv
├── pages/
│   └── 1_О_проекте.py     # Страница «О проекте» в Streamlit
├── service/               # REST API и Docker
│   ├── main.py            # FastAPI: POST /predict
│   ├── churn_pipeline.pkl # Копия модели для контейнера
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .dockerignore
├── requirements.txt       # Зависимости для Streamlit и обучения
└── README.md
```

---

## Быстрый старт

### Streamlit (локальный интерфейс)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Откройте в браузере форму в сайдбаре, введите параметры клиента и нажмите «Сделать прогноз».

### REST API (FastAPI)

```bash
cd service
pip install -r requirements.txt
uvicorn main:app --reload
```

Документация: http://127.0.0.1:8000/docs  
Эндпоинт: `POST /predict` — тело запроса в формате признаков датасета (см. Pydantic-модель в `service/main.py`).

### Docker (API)

```bash
cd service
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

---

## Модель и пайплайн

- **Алгоритм:** CatBoostClassifier в sklearn Pipeline.
- **Предобработка:**
  1. **TotalChargesCleaner** — приведение `TotalCharges` к числу, заполнение пропусков, флаг `TotalCharges_is_na`, признак `avg_charge_per_month`, удаление `customerID`.
  2. **ColumnTransformer** — StandardScaler для числовых признаков, OneHotEncoder для категориальных (`handle_unknown='ignore'`).
- **Обучение:** в `main.ipynb` (загрузка данных, разбиение, сборка пайплайна, сохранение в `churn_pipeline.pkl`).

Пайплайн принимает сырые данные в формате датасета и возвращает предсказание (0/1) и вероятность оттока без ручной предобработки.

---

## Пример использования пайплайна в коде

```python
import joblib
import pandas as pd

pipeline = joblib.load("churn_pipeline.pkl")
X_new = pd.read_csv("data/Telco-Customer-Churn.csv").drop(columns="Churn").head(10)
pred = pipeline.predict(X_new)
proba = pipeline.predict_proba(X_new)[:, 1]
```

---
