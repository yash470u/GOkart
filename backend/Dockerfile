FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    GOKART_MODEL_CACHE_SIZE=1

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-render.txt /app/backend/requirements-render.txt
RUN pip install --no-cache-dir -r /app/backend/requirements-render.txt

COPY . /app/backend

ARG DEMO_BUNDLE_URL=https://github.com/yash470u/GOkart/releases/download/v1.0.0-demo/gokart-demo-bundle.tar.gz
RUN mkdir -p /app/storage /app/storage/datasets /app/storage/checkpoints /app/storage/artifacts /app/storage/uploads /app/storage/demo_samples \
    && if [ -n "$DEMO_BUNDLE_URL" ]; then \
         curl -fsSL "$DEMO_BUNDLE_URL" | tar -xz -C /app/storage; \
       fi

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --app-dir /app/backend --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
