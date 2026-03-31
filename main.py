import os
import uuid
import json
import traceback
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import asyncio

from pipeline import process_audio

app = FastAPI(title="Music Sheet Generator", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
RESULTS_DIR = Path("results")
STATIC_DIR = Path("static")
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/results", StaticFiles(directory="results"), name="results")

jobs: dict = {}

ALLOWED_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aiff", ".aac", ".acc"}

@app.get("/")
async def root():
    return FileResponse("static/index.html")

@app.post("/upload")
async def upload_audio(file: UploadFile = File(...), track_type: str = Form("mix")):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")

    job_id = str(uuid.uuid4())
    upload_path = UPLOAD_DIR / f"{job_id}{ext}"

    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 50MB)")

    with open(upload_path, "wb") as f:
        f.write(content)

    jobs[job_id] = {"status": "processing", "filename": file.filename, "progress": 0}

    asyncio.create_task(run_pipeline(job_id, upload_path, track_type))

    return {"job_id": job_id, "status": "processing"}

async def run_pipeline(job_id: str, audio_path: Path, track_type: str):
    try:
        def update_progress(p, msg=""):
            jobs[job_id]["progress"] = p
            jobs[job_id]["message"] = msg

        result = await asyncio.get_event_loop().run_in_executor(
            None, process_audio, str(audio_path), job_id, str(RESULTS_DIR), track_type, update_progress
        )
        jobs[job_id].update({"status": "done", "progress": 100, **result})
    except Exception as e:
        jobs[job_id] = {"status": "error", "error": str(e), "trace": traceback.format_exc()}

@app.get("/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return jobs[job_id]

@app.get("/result/{job_id}/musicxml")
async def get_musicxml(job_id: str):
    path = RESULTS_DIR / f"{job_id}.xml"
    if not path.exists():
        raise HTTPException(404, "Result not ready")
    return FileResponse(path, media_type="application/xml", filename="sheet.xml")

@app.get("/result/{job_id}/midi")
async def get_midi(job_id: str):
    path = RESULTS_DIR / f"{job_id}.mid"
    if not path.exists():
        raise HTTPException(404, "MIDI not available")
    return FileResponse(path, media_type="audio/midi", filename="sheet.mid")

@app.get("/result/{job_id}/notes")
async def get_notes(job_id: str):
    path = RESULTS_DIR / f"{job_id}_notes.json"
    if not path.exists():
        raise HTTPException(404, "Notes not available")
    with open(path) as f:
        return json.load(f)

@app.get("/health")
async def health():
    return {"status": "ok"}
