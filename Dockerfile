# FastAPI (8000) и Streamlit (8501)
# по умолчанию запускается API, Streamlit — через docker-compose
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# данные в образ не кладём, только модель
COPY src/ src/
COPY app/ app/
COPY models/ models/
COPY reports/metrics.json reports/model_comparison.csv reports/
COPY reports/figures/ reports/figures/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
