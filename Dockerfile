# Forecast service and REST API, CPU only.
#
# The image holds the code (src/) and the configuration (configs/) only. The
# panel (derived from the Kaggle files, which may not be redistributed) and the
# trained models are mounted read-only when the container starts:
#
#   docker build -t forecast-hub-api .
#   docker run --rm -p 8000:8000 \
#     -v "$PWD/data/processed:/app/data/processed:ro" \
#     -v "$PWD/models:/app/models:ro" \
#     forecast-hub-api
#
# The service runs as uid 10001: on a Linux host the mounted files must be
# readable by that user (Docker Desktop's file sharing grants it). The image is
# built and run locally; it is not pushed to any registry.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# CPU-only PyTorch first (no CUDA libraries), then the serving packages.
# --no-compile: no bytecode caches on disk (222 MB); the modules the service
# imports are compiled in memory at start-up, which adds about 0.3 s.
COPY requirements-serve.txt .
RUN pip install --no-compile --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install --no-compile -r requirements-serve.txt

COPY src/ src/
COPY configs/ configs/

# Code readable by every user (the copies keep the host's file modes); empty
# mount points; the service runs as an unprivileged user.
RUN chmod -R a+rX src configs \
    && useradd --create-home --uid 10001 forecast \
    && mkdir -p data/processed models

USER forecast
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status != 200)"]

CMD ["python", "-m", "src.interfaces.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
