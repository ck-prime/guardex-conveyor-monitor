import asyncio
import hashlib
import json
import logging
import os
import re
import struct
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import cv2
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ROOT, Config, read_config, save_config
from .pipeline import run
from .video import VideoSource

LOG = logging.getLogger(__name__)
DATA = Path(os.getenv("GUARDEX_DATA_DIR", ROOT))
UPLOADS, OUTPUTS = DATA/"uploads", DATA/"outputs"
CONFIG = DATA/"configs/default.json"
MAX_UPLOAD = int(os.getenv("GUARDEX_UPLOAD_BYTES", str(512*1024*1024)))
SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ARTIFACTS = {"annotated.mp4", "metrics.json", "frame_metrics.csv", "counting_events.csv", "summary.json"}
TERMINAL = {"COMPLETED", "FAILED", "STOPPED"}
Status = Literal["CREATED", "READY", "PROCESSING", "RUNNING", "PAUSED", "STOPPING",
                 "STOPPED", "COMPLETED", "FAILED"]


class SessionRequest(BaseModel):
    kind: Literal["offline", "replay", "webcam", "rtsp"]
    video_id: str | None = None
    camera: int = Field(0, ge=0, le=63)
    url: str | None = Field(None, max_length=2048)
    record: bool = False
    config: Config | None = None


class SessionResponse(BaseModel):
    session_id: str
    status: Status
    error: str | None = None
    metrics: dict | None = None
    summary: dict | None = None


@dataclass
class Session:
    id: str
    request: SessionRequest
    source: str | int
    config: Config
    status: Status = "READY"
    error: str | None = None
    metrics: dict | None = None
    summary: dict | None = None
    jpeg: tuple[int, bytes] | None = None
    viewers: int = 0
    last_jpeg: float = 0.
    worker: threading.Thread | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    cancel: threading.Event = field(default_factory=threading.Event)
    gate: threading.Event = field(default_factory=threading.Event)

    def snapshot(self):
        with self.lock:
            return SessionResponse(session_id=self.id, status=self.status, error=self.error,
                                   metrics=self.metrics, summary=self.summary).model_dump()

    @property
    def running_status(self):
        return "PROCESSING" if self.request.kind == "offline" else "RUNNING"

    @property
    def folder(self):
        return OUTPUTS/self.id

    def publish(self, metrics, frame):
        with self.lock:
            self.metrics = metrics
            viewers = self.viewers
        now = time.monotonic()
        if viewers and self.request.kind != "offline" and now-self.last_jpeg >= .075:
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality])
            if ok:
                self.jpeg = (metrics["frame_id"], encoded.tobytes())
                self.last_jpeg = now

    def process(self):
        try:
            summary = run(self.source, self.config, self.folder, record=self.request.record or
                          self.request.kind == "offline", realtime=self.request.kind == "replay",
                          cancel=self.cancel, ready=self.gate, publish=self.publish)
            with self.lock:
                self.summary = summary
                self.status = "STOPPED" if self.cancel.is_set() else "COMPLETED"
                if self.status == "COMPLETED" and self.metrics:
                    self.metrics = self.metrics | {"progress": 100}
        except Exception as error:
            LOG.exception("Session %s failed", self.id)
            with self.lock:
                if self.cancel.is_set():
                    self.status = "STOPPED"
                else:
                    self.status = "FAILED"
                    self.error = str(error) if isinstance(error, (ValueError, FileNotFoundError, RuntimeError)) and (
                        self.request.kind != "rtsp") else "Processing failed. See server logs."


SESSIONS: dict[str, Session] = {}
LOCK = threading.RLock()


@asynccontextmanager
async def lifespan(_app):
    UPLOADS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    yield
    with LOCK:
        workers = [s for s in SESSIONS.values() if s.worker and s.worker.is_alive()]
        for session in workers:
            session.cancel.set()
            session.gate.set()
    for session in workers:
        await asyncio.to_thread(session.worker.join, 10)


app = FastAPI(title="Guardex Conveyor Monitor", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT/"app/static"), name="static")


@app.middleware("http")
async def limit_upload(request: Request, call_next):
    if request.method == "POST" and request.url.path == "/api/videos/upload":
        length = request.headers.get("content-length")
        if length is not None and (not length.isdecimal() or int(length) > MAX_UPLOAD + 65536):
            return JSONResponse({"detail": "Video exceeds upload size limit"}, status_code=413)
    return await call_next(request)


def get_session(session_id):
    with LOCK:
        session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    return session


def get_video(video_id):
    if video_id == "sample" and (ROOT/"sample_video.mp4").is_file():
        return ROOT/"sample_video.mp4"
    if not video_id or not re.fullmatch("[a-f0-9]{32}", video_id):
        raise HTTPException(404, "Video not found")
    for path in UPLOADS.glob(f"{video_id}.*"):
        if path.suffix in SUFFIXES and path.is_file():
            return path
    raise HTTPException(404, "Video not found")


@lru_cache(maxsize=1)
def sample_digest():
    source = ROOT/"sample_video.mp4"
    if source.is_file():
        with source.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    return None


def video_metadata(path):
    try:
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"filename": path.name, "profile": "default"}
    return {"filename": metadata.get("filename", path.name),
            "profile": metadata.get("profile", "default")}


@app.get("/")
def index():
    return FileResponse(ROOT/"app/static/index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "sample": (ROOT/"sample_video.mp4").is_file()}


@app.get("/api/config", response_model=Config)
def config_get(profile: Literal["default", "sample"] = "default"):
    with LOCK:
        if profile == "sample":
            return read_config(ROOT/"configs/sample_video.json")
        return read_config(CONFIG if CONFIG.exists() else None)


@app.put("/api/config", response_model=Config)
def config_put(config: Config):
    with LOCK:
        save_config(config, CONFIG)
    return config


def preview(path):
    with VideoSource(path) as video:
        packet = next(iter(video))
        height, width = packet.frame.shape[:2]
        ok, jpeg = cv2.imencode(".jpg", packet.frame)
        if not ok:
            raise ValueError("Unable to encode preview")
        return jpeg.tobytes(), dict(width=width, height=height, fps=video.fps, frames=video.frames)


@app.get("/api/videos/{video_id}/preview")
def video_preview(video_id: str):
    try:
        jpeg, _ = preview(get_video(video_id))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return Response(jpeg, media_type="image/jpeg")


@app.get("/api/videos")
def videos():
    result = [{"video_id": "sample", "filename": "Sample video", "profile": "sample"}] if (ROOT/"sample_video.mp4").is_file() else []
    paths = [p for p in UPLOADS.iterdir() if p.suffix in SUFFIXES and re.fullmatch("[a-f0-9]{32}", p.stem)]
    for path in sorted(paths, key=lambda item: item.stat().st_mtime, reverse=True):
        result.append({"video_id": path.stem} | video_metadata(path))
    return result


@app.post("/api/videos/upload", status_code=201)
def upload(file: UploadFile):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUFFIXES:
        raise HTTPException(415, "Supported video types are MP4, AVI, MOV, MKV, and WebM")
    key = uuid.uuid4().hex
    temporary = UPLOADS/(key+".upload"+suffix)
    size = 0
    digest = hashlib.sha256()
    try:
        with temporary.open("xb") as output:
            while chunk := file.file.read(1024*1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Video exceeds upload size limit")
                digest.update(chunk)
                output.write(chunk)
        try:
            _, details = preview(temporary)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        temporary.replace(UPLOADS/(key+suffix))
        profile = "sample" if digest.hexdigest() == sample_digest() else "default"
        metadata = {"filename": file.filename, "profile": profile}
        (UPLOADS/(key+".json")).write_text(json.dumps(metadata), encoding="utf-8")
    finally:
        temporary.unlink(missing_ok=True)
        file.file.close()
    return {"video_id": key, "size": size} | metadata | details


@app.get("/api/cameras")
def cameras():
    return {"indexes": list(range(4)), "probed": False, "location": "backend machine"}


@app.post("/api/sessions", status_code=201, response_model=SessionResponse)
def create_session(request: SessionRequest):
    profile = "default"
    if request.kind in {"offline", "replay"}:
        path = get_video(request.video_id)
        source = str(path)
        profile = "sample" if request.video_id == "sample" else video_metadata(path)["profile"]
    elif request.kind == "webcam":
        source = request.camera
    else:
        source = request.url or ""
        try:
            parsed = urlsplit(source)
            valid = parsed.scheme.lower() in {"rtsp", "rtsps"} and bool(parsed.hostname)
            _ = parsed.port
        except ValueError:
            valid = False
        if not valid:
            raise HTTPException(422, "Enter a valid RTSP camera URL")
    with LOCK:
        for key, old in list(SESSIONS.items()):
            if len(SESSIONS) < 32:
                break
            if old.status in TERMINAL or old.status == "READY":
                del SESSIONS[key]
        key = uuid.uuid4().hex
        config = request.config or config_get(profile)
        session = SESSIONS[key] = Session(key, request, source, config)
        return session.snapshot()


@app.get("/api/sessions/{session_id}", response_model=SessionResponse)
def session_get(session_id: str):
    return get_session(session_id).snapshot()


Action = Literal["start", "pause", "resume", "stop", "reset"]


@app.post("/api/sessions/{session_id}/{action}", response_model=SessionResponse)
def session_control(session_id: str, action: Action):
    session = get_session(session_id)
    with LOCK, session.lock:
        state = session.status
        if action == "reset" and state in TERMINAL:
            key = uuid.uuid4().hex
            replacement = SESSIONS[key] = Session(key, session.request, session.source, session.config)
            return replacement.snapshot()
        if action == "start" and state == "READY":
            if any(s.worker and s.worker.is_alive() for s in SESSIONS.values()):
                raise HTTPException(409, "Another session is active")
            session.gate.set()
            session.status = session.running_status
            session.worker = threading.Thread(target=session.process, daemon=True, name=f"guardex-{session.id[:8]}")
            session.worker.start()
        elif action == "pause" and state in {"PROCESSING", "RUNNING"}:
            session.gate.clear()
            session.status = "PAUSED"
        elif action == "resume" and state == "PAUSED":
            session.gate.set()
            session.status = session.running_status
        elif action == "stop" and state in {"PROCESSING", "RUNNING", "PAUSED", "READY"}:
            session.cancel.set()
            session.gate.set()
            session.status = "STOPPED" if state == "READY" else "STOPPING"
        else:
            raise HTTPException(409, f"Cannot {action} a session in state {state}")
        return session.snapshot()


@app.get("/api/sessions/{session_id}/metrics")
def metrics_get(session_id: str, at: float | None = Query(None, ge=0, le=1e9)):
    session = get_session(session_id)
    if at is not None:
        path = artifact(session_id, "metrics.json")
        summary = session.summary or {}
        if not summary.get("frames"):
            raise HTTPException(404, "No recorded measurements")
        frame = min(summary["frames"]-1, int(at*summary["playback_fps"]+1e-6))
        with (session.folder/"metrics.index").open("rb") as index, path.open("rb") as data:
            index.seek(frame*8)
            data.seek(struct.unpack("<Q", index.read(8))[0])
            return json.loads(data.readline().rstrip().rstrip(b","))
    snapshot = session.snapshot()
    return (snapshot["metrics"] or {}) | {"session_id": session.id, "status": snapshot["status"]}


def artifact(session_id, name):
    session = get_session(session_id)
    path = session.folder/name
    if name not in ARTIFACTS or session.status not in {"COMPLETED", "STOPPED"} or not path.is_file():
        raise HTTPException(404, "Artifact is unavailable")
    return path


@app.get("/api/sessions/{session_id}/video")
def video_get(session_id: str):
    return FileResponse(artifact(session_id, "annotated.mp4"), media_type="video/mp4")


@app.get("/api/sessions/{session_id}/events")
def events_get(session_id: str):
    return FileResponse(artifact(session_id, "counting_events.csv"), media_type="text/csv")


@app.get("/api/sessions/{session_id}/download/{name}")
def download(session_id: str, name: str):
    return FileResponse(artifact(session_id, name), filename=name)


@app.get("/api/sessions/{session_id}/stream")
async def stream(session_id: str):
    session = get_session(session_id)
    if session.request.kind == "offline":
        raise HTTPException(409, "Offline sessions provide an annotated video after processing")

    async def frames():
        with session.lock:
            session.viewers += 1
        last = None
        try:
            while True:
                value = session.jpeg
                if value and value[0] != last:
                    last, jpeg = value
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+jpeg+b"\r\n"
                if session.status in TERMINAL:
                    break
                await asyncio.sleep(.025)
        finally:
            with session.lock:
                session.viewers -= 1

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws/sessions/{session_id}")
async def websocket(websocket: WebSocket, session_id: str):
    try:
        session = get_session(session_id)
    except HTTPException:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        while True:
            snapshot = session.snapshot()
            await websocket.send_json(snapshot)
            if snapshot["status"] in TERMINAL:
                await websocket.close()
                break
            try:
                message = await asyncio.wait_for(websocket.receive(), 1/session.config.metrics_hz)
                if message["type"] == "websocket.disconnect":
                    break
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        pass

