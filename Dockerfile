FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg build-essential && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# UI + сервер
COPY server.py .
COPY ui ./ui

EXPOSE 8000
ENV XDG_CACHE_HOME=/models_cache

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
