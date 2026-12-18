from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, WebSocket
from fastapi.responses import FileResponse, HTMLResponse
from starlette.websockets import WebSocketDisconnect

from backend.analysis import STEMS
from backend.pipeline import process_session, read_manifest, write_manifest


ROOT = Path(__file__).resolve().parent.parent
STORAGE_ROOT = ROOT / "storage"
FRONTEND_ROOT = ROOT / "frontend"
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp3", ".wav"}

app = FastAPI(title="Raag Sync Studio", version="1.0.0")
_rooms: dict[str, set[WebSocket]] = {}
_room_lock = asyncio.Lock()
_sync_states: dict[str, dict[str, Any]] = {}


def _session_dir(session_id: str) -> Path:
    try:
        canonical_id = str(uuid.UUID(session_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    path = (STORAGE_ROOT / canonical_id).resolve()
    if not path.is_relative_to(STORAGE_ROOT.resolve()):
        raise HTTPException(status_code=404, detail="Session not found")
    return path


def _load_manifest(session_id: str) -> dict[str, Any]:
    directory = _session_dir(session_id)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise HTTPException(status_code=404, detail="Session not found")
    try:
        return read_manifest(directory)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Could not read session manifest") from exc


@app.get("/", response_class=HTMLResponse)
async def home() -> FileResponse:
    return FileResponse(FRONTEND_ROOT / "studio.html")


@app.post("/api/sessions", status_code=202)
async def create_session(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> dict[str, str]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Upload an MP3 or WAV audio file")

    session_id = str(uuid.uuid4())
    session_dir = STORAGE_ROOT / session_id
    session_dir.mkdir(parents=True, exist_ok=False)
    source_name = f"original{suffix}"
    source_path = session_dir / source_name
    byte_count = 0
    try:
        with source_path.open("wb") as destination:
            while chunk := await file.read(1024 * 1024):
                byte_count += len(chunk)
                if byte_count > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Maximum upload size is 500 MiB")
                destination.write(chunk)
    except Exception:
        source_path.unlink(missing_ok=True)
        session_dir.rmdir()
        raise
    finally:
        await file.close()

    if byte_count == 0:
        source_path.unlink(missing_ok=True)
        session_dir.rmdir()
        raise HTTPException(status_code=400, detail="The uploaded file is empty")

    manifest = {
        "session_id": session_id,
        "status": "queued",
        "source_filename": Path(file.filename or source_name).name,
        "source_file": source_name,
        "original_audio_url": f"/media/{session_id}/original",
        "stems": {},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_manifest(session_dir, manifest)
    background_tasks.add_task(process_session, session_dir)
    return {"session_id": session_id, "status": "queued", "studio_url": f"/studio/{session_id}"}


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> dict[str, Any]:
    return _load_manifest(session_id)


@app.get("/studio/{session_id}")
async def studio(session_id: str) -> FileResponse:
    _load_manifest(session_id)
    return FileResponse(FRONTEND_ROOT / "studio.html")


@app.get("/play/{session_id}/{stem}")
async def play_page(session_id: str, stem: str, mode: str = "audio") -> FileResponse:
    manifest = _load_manifest(session_id)
    if stem not in STEMS:
        raise HTTPException(status_code=404, detail="Unknown stem")
    if mode not in {"audio", "guide"}:
        raise HTTPException(status_code=400, detail="Mode must be 'audio' or 'guide'")
    if manifest.get("status") != "ready":
        raise HTTPException(status_code=409, detail=f"Session status: {manifest.get('status')}")
    return FileResponse(FRONTEND_ROOT / "player.html")


@app.get("/media/{session_id}/original")
async def original_audio(session_id: str) -> FileResponse:
    manifest = _load_manifest(session_id)
    path = _session_dir(session_id) / manifest["source_file"]
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Original audio not found")
    return FileResponse(path, filename=manifest["source_filename"])


@app.get("/media/{session_id}/{stem}")
async def stem_audio(session_id: str, stem: str) -> FileResponse:
    manifest = _load_manifest(session_id)
    if stem not in STEMS:
        raise HTTPException(status_code=404, detail="Unknown stem")
    if manifest.get("status") != "ready":
        raise HTTPException(status_code=409, detail=f"Session status: {manifest.get('status')}")
    path = _session_dir(session_id) / "stems" / f"{stem}.wav"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Stem audio not found")
    return FileResponse(path, media_type="audio/wav", filename=f"{stem}.wav")


@app.websocket("/ws/sync/{session_id}")
async def sync_socket(websocket: WebSocket, session_id: str) -> None:
    try:
        directory = _session_dir(session_id)
        if not (directory / "manifest.json").is_file():
            await websocket.close(code=4404)
            return
    except HTTPException:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    async with _room_lock:
        _rooms.setdefault(session_id, set()).add(websocket)
    state = _sync_states.setdefault(
        session_id,
        {"playing": False, "position_sec": 0.0, "server_time_ms": _now_ms()},
    )
    await websocket.send_json({**state, "type": "state"})
    try:
        while True:
            message = await websocket.receive_json()
            if not isinstance(message, dict):
                continue
            message_type = message.get("type")
            if message_type == "ping":
                await websocket.send_json(
                    {"type": "pong", "server_time_ms": _now_ms(), "client_time_ms": message.get("client_time_ms")}
                )
            elif message_type in {"play", "pause", "seek"}:
                position = message.get("position_sec", 0)
                if not isinstance(position, (int, float)) or not math.isfinite(position):
                    continue
                try:
                    manifest = _load_manifest(session_id)
                except HTTPException:
                    continue
                duration = float(manifest.get("analysis", {}).get("duration_sec", position))
                position = min(max(float(position), 0.0), max(duration, 0.0))
                previous = _sync_states.get(
                    session_id, {"playing": False, "position_sec": 0.0}
                )
                state = {
                    "type": "state",
                    "playing": message_type == "play" if message_type != "seek" else previous["playing"],
                    "position_sec": position,
                    "server_time_ms": _now_ms(),
                }
                _sync_states[session_id] = state
                await _broadcast(session_id, state)
    except WebSocketDisconnect:
        pass
    finally:
        async with _room_lock:
            room = _rooms.get(session_id)
            if room is not None:
                room.discard(websocket)
                if not room:
                    _rooms.pop(session_id, None)


async def _broadcast(session_id: str, payload: dict[str, Any]) -> None:
    async with _room_lock:
        clients = tuple(_rooms.get(session_id, ()))
    disconnected: list[WebSocket] = []
    for client in clients:
        try:
            await client.send_json(payload)
        except (WebSocketDisconnect, RuntimeError):
            disconnected.append(client)
    if disconnected:
        async with _room_lock:
            room = _rooms.get(session_id, set())
            room.difference_update(disconnected)


def _now_ms() -> int:
    return round(time.time() * 1000)
