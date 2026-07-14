"""FastAPI service exposing crowd counting as REST + live MJPEG stream.

Run:  uvicorn api.server:app --host 0.0.0.0 --port 8000
"""
import cv2
import os
import shutil
import threading
import time
from typing import Dict, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

from core.config import AppConfig
from core.pipeline import CrowdPipeline

app = FastAPI(title="CrowdVision API", version="1.0.0")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

_state = {"pipeline": None, "thread": None, "stop": False, "latest_meta": {}, "latest_jpeg": None}
_lock = threading.Lock()


class StartRequest(BaseModel):
    source: str = "0"
    config_path: Optional[str] = None


def _worker():
    pipeline: CrowdPipeline = _state["pipeline"]

    def on_frame(vis, meta):
        ok, buf = cv2.imencode(".jpg", vis)
        with _lock:
            _state["latest_meta"] = meta
            if ok:
                _state["latest_jpeg"] = buf.tobytes()
        if _state["stop"]:
            raise KeyboardInterrupt

    try:
        pipeline.run_loop(on_frame=on_frame)
    except KeyboardInterrupt:
        pass


@app.post("/upload")
def upload_video(file: UploadFile = File(...)):
    """Save an uploaded stored video and return the path to pass into /start."""
    dest = os.path.join(UPLOAD_DIR, file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"status": "uploaded", "path": dest}


@app.post("/start")
def start(req: StartRequest):
    if _state["pipeline"] is not None:
        raise HTTPException(400, "Pipeline already running. Call /stop first.")
    cfg = AppConfig.from_yaml(req.config_path) if req.config_path else AppConfig()
    cfg.source = req.source
    _state["pipeline"] = CrowdPipeline(cfg)
    _state["stop"] = False
    t = threading.Thread(target=_worker, daemon=True)
    _state["thread"] = t
    t.start()
    return {"status": "started", "source": req.source}


@app.post("/stop")
def stop():
    if _state["pipeline"] is None:
        raise HTTPException(400, "Pipeline not running.")
    _state["stop"] = True
    _state["thread"].join(timeout=5)
    _state["pipeline"] = None
    return {"status": "stopped"}


@app.get("/count")
def count():
    with _lock:
        meta = _state["latest_meta"]
    if not meta:
        raise HTTPException(404, "No data yet. Is the pipeline running?")
    return JSONResponse(meta)


@app.get("/report")
def report():
    pipeline: CrowdPipeline = _state["pipeline"]
    if pipeline is None:
        raise HTTPException(400, "Pipeline not running.")
    return JSONResponse(pipeline.reporter.summary())


def _mjpeg_gen():
    while True:
        with _lock:
            frame = _state["latest_jpeg"]
        if frame is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.05)


@app.get("/stream")
def stream():
    if _state["pipeline"] is None:
        raise HTTPException(400, "Pipeline not running. Call /start first.")
    return StreamingResponse(_mjpeg_gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/health")
def health():
    return {"status": "ok", "running": _state["pipeline"] is not None}
