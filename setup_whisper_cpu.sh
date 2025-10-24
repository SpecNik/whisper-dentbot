#!/usr/bin/env bash
set -euo pipefail

# === Настройки (можешь менять перед запуском) ===
APP_DIR="${HOME}/whisper-server"
MODEL_NAME="small"          # tiny | base | small | medium | large-v3 | large-v3-turbo (CPU медленно на large)
COMPUTE_TYPE="int8"         # int8 | int8_float16 (для CPU)
NUM_WORKERS="$(nproc)"      # потоков = числу vCPU
PORT="8000"                 # внешний порт API

echo "[1/6] Подготовка директории: ${APP_DIR}"
mkdir -p "${APP_DIR}"/{data}
cd "${APP_DIR}"

echo "[2/6] Установка Docker и Compose (если не установлены)"
if ! command -v docker >/dev/null 2>&1; then
  sudo apt update
  sudo apt install -y ca-certificates curl gnupg
  sudo install -m 0755 -d /etc/apt/keyrings || true
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
$(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt update
  sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  sudo usermod -aG docker "$USER" || true
  echo "=> Docker установлен. Если это первый раз, после скрипта перелогинься, чтобы применять группу 'docker'."
fi

echo "[3/6] Генерация файлов проекта"

# Dockerfile
cat > Dockerfile <<'EOF'
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg build-essential && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .

EXPOSE 8000
ENV XDG_CACHE_HOME=/models_cache

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
EOF

# requirements.txt
cat > requirements.txt <<'EOF'
fastapi==0.115.0
uvicorn[standard]==0.30.6
pydantic==2.9.2
python-multipart==0.0.9
faster-whisper==1.0.3
EOF

# server.py
cat > server.py <<'EOF'
import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from faster_whisper import WhisperModel
import tempfile
from typing import Optional, List

app = FastAPI(title="Whisper ASR (CPU)", version="1.0")

MODEL_NAME = os.getenv("MODEL_NAME", "small")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")
NUM_WORKERS = int(os.getenv("NUM_WORKERS", str(os.cpu_count() or 2)))

_model: WhisperModel | None = None
def get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel(
            MODEL_NAME,
            device="cpu",
            compute_type=COMPUTE_TYPE,
            num_workers=NUM_WORKERS,
            download_root=os.getenv("XDG_CACHE_HOME", None)
        )
    return _model

class Segment(BaseModel):
    start: float
    end: float
    text: str

class TranscribeResponse(BaseModel):
    text: str
    segments: List[Segment]
    language: str

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "compute_type": COMPUTE_TYPE, "workers": NUM_WORKERS}

@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    task: Optional[str] = Form("transcribe"),
    vad_filter: Optional[bool] = Form(True)
):
    if task not in ("transcribe", "translate"):
        raise HTTPException(400, "task must be 'transcribe' or 'translate'")

    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(file.filename or "")[-1], delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        model = get_model()
        segments_iter, info = model.transcribe(
            tmp_path,
            language=language,
            task=task,
            vad_filter=vad_filter,
            vad_parameters=dict(min_silence_duration_ms=500),
            beam_size=5,
        )

        out_segments = []
        out_text_parts = []
        for seg in segments_iter:
            out_segments.append(Segment(start=seg.start, end=seg.end, text=seg.text))
            out_text_parts.append(seg.text)

        return TranscribeResponse(
            text=(" ".join(out_text_parts)).strip(),
            segments=out_segments,
            language=info.language
        )
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
EOF

# docker-compose.yml
cat > docker-compose.yml <<EOF
services:
  whisper:
    build: .
    image: local/whisper-cpu:latest
    container_name: whisper-cpu
    restart: unless-stopped
    ports:
      - "${PORT}:8000"
    environment:
      MODEL_NAME: ${MODEL_NAME}
      COMPUTE_TYPE: ${COMPUTE_TYPE}
      NUM_WORKERS: "${NUM_WORKERS}"
      XDG_CACHE_HOME: /models_cache
    volumes:
      - models_cache:/models_cache
      - ./data:/data

volumes:
  models_cache:
EOF

echo "[4/6] Сборка образа"
docker compose build

echo "[5/6] Запуск сервиса"
docker compose up -d

echo "[6/6] Проверка статуса"
sleep 2
set +e
curl -s "http://localhost:${PORT}/health" || true
set -e

cat <<'TIP'

=== Готово! ===
Документация (Swagger UI):  http://<SERVER_IP>:8000/docs
Проверка здоровья:
  curl http://localhost:8000/health

Тест распознавания (положи аудио в ./data):
  curl -X POST "http://localhost:8000/transcribe" \
    -F "file=@data/test.m4a" \
    -F "language=ru" \
    -F "task=transcribe"

Смена модели:
  # отредактируй docker-compose.yml (MODEL_NAME) и перезапусти:
  docker compose up -d

Логи:
  docker compose logs -f

Остановка/удаление:
  docker compose down
TIP
