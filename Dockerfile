FROM python:3.11-slim

# XGBoost'un çalışma zamanında ihtiyaç duyduğu OpenMP kütüphanesi.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV FLASK_HOST=0.0.0.0 \
    FLASK_PORT=5000 \
    PYTHONUNBUFFERED=1 \
    ARTIFACTS_DIR=/app/artifacts

EXPOSE 5000
CMD ["python", "app.py"]
