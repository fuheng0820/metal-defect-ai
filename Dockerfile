FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MATERIALINSPECT_ALLOW_MOCK_FALLBACK=false

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && python -m pip install -r requirements.txt

COPY . .
RUN mkdir -p storage/models storage/datasets storage/uploads storage/outputs storage/reports runtime

CMD ["sh", "-c", "python scripts/bootstrap_deployment.py && exec python -m uvicorn scripts.public_preview:app --host 0.0.0.0 --port ${PORT:-8000}"]
