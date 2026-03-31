# Harmonia — Music Sheet Generator

A web platform that converts any audio file (MP3, WAV, FLAC, M4A, OGG, AIFF)
into sheet music, using AI-powered pitch transcription.

## Stack

| Layer | Technology |
|-------|-----------|
| Backend API | FastAPI + Uvicorn |
| Audio loading | librosa |
| AI transcription | Basic Pitch (Spotify) |
| Score building | music21 |
| Sheet renderer | VexFlow 4 (browser) |
| Export | MusicXML, MIDI, Print-to-PDF |

## Setup

### 1. Create a Python virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Basic Pitch will automatically download its ML model (~100MB) on first run.

### 3. Run the server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open in browser

```
http://localhost:8000
```

## How it works

```
Audio file
   ↓
librosa         — loads audio, detects tempo & key
   ↓
Basic Pitch     — AI pitch/note transcription (polyphonic)
   ↓
music21         — builds a musical Score with correct durations
   ↓
MusicXML / MIDI — exported for download
   ↓
VexFlow (JS)    — renders the staff notation in the browser
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/upload` | Upload an audio file, returns `job_id` |
| GET | `/status/{job_id}` | Poll processing progress |
| GET | `/result/{job_id}/notes` | JSON note data for frontend |
| GET | `/result/{job_id}/musicxml` | Download MusicXML |
| GET | `/result/{job_id}/midi` | Download MIDI |

## Tips for best results

- **Solo instruments** (piano, guitar, violin) transcribe most accurately
- **Clear recordings** without reverb work better
- **Shorter clips** (under 2 minutes) are faster and produce cleaner output
- Basic Pitch handles **polyphonic** audio but complex chords may have some errors

## Project structure

```
music2sheet/
├── main.py            # FastAPI app & routes
├── pipeline.py        # Audio processing pipeline
├── requirements.txt
├── static/
│   └── index.html     # Frontend (VexFlow + upload UI)
├── uploads/           # Temporary audio files (auto-created)
└── results/           # Output XML, MIDI, JSON (auto-created)
```

## Extending the project

- **User accounts**: Add SQLite + SQLAlchemy to persist job history
- **Background workers**: Replace asyncio tasks with Celery + Redis for production
- **Better rendering**: Integrate MuseScore CLI for PDF export
- **Instrument detection**: Add a classification model to auto-select clef
- **Cloud storage**: Swap local `uploads/` and `results/` with S3
