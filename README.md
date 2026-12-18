# Raag Sync Studio

Raag Sync Studio is a local FastAPI app for separating Hindi songs into practice stems, inspecting beat/onset estimates, and following time-synced practice cues in separate browser tabs. It accepts MP3 and WAV uploads. Demucs and model weights are required for separation; first-time model use may download weights and can take several minutes.

Song section boundaries are estimated by librosa MFCC clustering and the Intro, Mukhda/Verse, Antara/Chorus, and Outro labels are heuristic—not lyric-aware or ground-truth annotations. The included WAV is synthetic and contains layered tones and percussion rather than recorded vocals.

## Requirements

- Python 3.11 (recommended)
- FFmpeg available on `PATH` for Demucs audio decoding
- A network connection the first time Demucs downloads its models

## Run locally

From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python samples/generate_fixture.py
uvicorn backend.app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000), upload `samples/synthetic_hindi_song.wav` or a local MP3/WAV, and wait for processing to finish. The session page contains a master controller and shareable audio/guide links for each stem. Sessions and manifests are stored in `storage/{session_id}/`.

The app tries `htdemucs_6s` first, then retries with `htdemucs` on CPU. When the four-stem fallback has no guitar or piano output, it creates silent WAV placeholders and records a warning in the manifest. A failed separation or analysis is also recorded in the manifest and shown in the studio.

## Tests

```bash
source .venv/bin/activate
pytest -q
```

## Routes

- `POST /api/sessions` — upload MP3/WAV; returns a session ID and studio URL.
- `GET /api/sessions/{session_id}` — read processing status, analysis, stem links, and cues.
- `/studio/{session_id}` — master playback controller.
- `/play/{session_id}/{stem}?mode=audio` — synchronized stem audio.
- `/play/{session_id}/{stem}?mode=guide` — synchronized practice cues (optional browser speech).
- `/ws/sync/{session_id}` — WebSocket playback-state broadcast.
