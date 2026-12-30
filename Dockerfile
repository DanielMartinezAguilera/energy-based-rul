# Production image of the RUL API (src/rul_service). Build and run:
#   docker build -t energy-rul-api .
#   docker run --rm -p 8080:8080 energy-rul-api      -> http://127.0.0.1:8080/docs
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Dependencies first: this layer is reused while the requirements do not change.
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

# Only what the service needs: code, frozen model and the example shown in /docs.
COPY src ./src
COPY models ./models
COPY examples ./examples

# The service never needs root.
RUN useradd --no-create-home --uid 10001 app
USER app

# Hosting platforms such as Cloud Run choose the port through $PORT.
ENV PORT=8080
EXPOSE 8080

# Healthy means that the model is loaded, not only that the server answers.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import json, os, urllib.request as u; assert json.load(u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health'))['model_loaded']"]

CMD ["sh", "-c", "exec uvicorn rul_service.api:app --host 0.0.0.0 --port ${PORT}"]
