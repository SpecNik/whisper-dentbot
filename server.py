import os
import tempfile
from typing import Optional, List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from faster_whisper import WhisperModel

app = FastAPI(title="Whisper ASR (CPU) + UI", version="1.1")

# Настройки модели
MODEL_NAME = os.getenv("MODEL_NAME", "small")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")
NUM_WORKERS = int(os.getenv("NUM_WORKERS", str(os.cpu_count() or 2)))

# Хранилище модели (ленивая загрузка)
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

# Pydantic-схемы
class Segment(BaseModel):
    start: float
    end: float
    text: str

class TranscribeResponse(BaseModel):
    text: str
    segments: List[Segment]
    language: str

# === API ===
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "compute_type": COMPUTE_TYPE, "workers": NUM_WORKERS}

@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),         # "ru", "en", etc., пусто = авто
    task: Optional[str] = Form("transcribe"),     # "transcribe" | "translate"
    vad_filter: Optional[bool] = Form(True)       # фильтр пауз/тишины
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
            s = Segment(start=seg.start, end=seg.end, text=seg.text)
            out_segments.append(s)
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

# === Простой веб-UI ===
@app.get("/ui", response_class=HTMLResponse)
def ui():
    return FileResponse("ui/index.html")

# Раздача статических файлов, если решишь добавить стили/скрипты
if os.path.isdir("ui/static"):
    app.mount("/static", StaticFiles(directory="ui/static"), name="static")
