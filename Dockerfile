FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY web/ web/
COPY scripts/ scripts/

ARG APP_UID=1001
RUN useradd --uid ${APP_UID} --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/processed /app/data/cache \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 6060

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:6060/api/v1/health || exit 1

CMD ["uvicorn", "findwise.api.main:app", "--host", "0.0.0.0", "--port", "6060", "--workers", "1", "--proxy-headers"]
