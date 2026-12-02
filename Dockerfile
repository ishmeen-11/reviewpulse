# One image runs every component: the Streamlit app, the Kafka producer
# (CronJob) and the Kafka consumer (Deployment). Only the command differs.
FROM python:3.11-slim

# WITH_SEMANTIC=0 skips torch + sentence-transformers (~1 GB smaller image);
# the app then falls back to keyword search.
ARG WITH_SEMANTIC=1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

# Dependencies first, so code changes don't invalidate this layer
COPY requirements-core.txt requirements.txt ./
RUN if [ "$WITH_SEMANTIC" = "1" ]; then pip install -r requirements.txt; \
    else pip install -r requirements-core.txt; fi

COPY reviewpulse ./reviewpulse
COPY eval ./eval
COPY data ./data
COPY app.py ./

# Don't run as root
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER 10001

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
