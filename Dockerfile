# Serving image: FastAPI + the exported champion model.
# Build:  python -m src.export_model          (writes model_export/)
#         docker build -t machine-failure-api .
# Run:    docker run --rm -p 8000:8000 -v "$PWD/prediction_logs:/app/prediction_logs" machine-failure-api
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_URI=/app/model \
    PREDICTION_LOG_DIR=/app/prediction_logs

# xgboost needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first so code changes do not invalidate this layer
COPY requirements.txt requirements-serve.txt ./
RUN pip install -r requirements-serve.txt

COPY src ./src
COPY model_export ./model

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
