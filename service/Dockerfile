# Churn Prediction API — образ только для сервиса (минимальный контекст)
FROM python:3.11-slim

WORKDIR /app

# Зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Код и артефакт модели
COPY main.py .
COPY churn_pipeline.pkl .

# Порт и запуск
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
