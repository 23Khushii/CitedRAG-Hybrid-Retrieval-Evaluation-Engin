# =========================
# Backend
# =========================
FROM python:3.10-slim AS backend

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    HF_HOME=/model-cache

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip setuptools wheel

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
    torch==2.9.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple

COPY requirements-api.txt /app/requirements-api.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
    --index-url https://pypi.org/simple \
    PyYAML==6.0.2 \
    -r requirements-api.txt

COPY app/ /app/app/
COPY scripts/ /app/scripts/

EXPOSE 8000

CMD ["sh", "-c", "python -m scripts.ensure_index && exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"]

# =========================
# Frontend
# =========================
FROM python:3.10-slim AS frontend

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip setuptools wheel

COPY requirements-ui.txt /app/requirements-ui.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements-ui.txt

COPY frontend/ /app/frontend/

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "frontend/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=fals