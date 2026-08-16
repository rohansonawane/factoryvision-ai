FROM python:3.11-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ARTIFACTS_DIR=/app/artifacts \
    MODELS_DIR=/app/artifacts/models \
    API_PORT=8103

COPY pyproject.toml README.md /app/
COPY src /app/src
COPY artifacts /app/artifacts
COPY configs /app/configs

RUN pip install --no-cache-dir -e . \
    && useradd --create-home --uid 1001 appuser \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8103
HEALTHCHECK --interval=20s --timeout=5s --retries=5 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8103/health')"
CMD ["uvicorn", "factoryvision.api.app:app", "--host", "0.0.0.0", "--port", "8103"]
