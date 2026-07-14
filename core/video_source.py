"""Unified frame source: webcam index, IP/RTSP/CCTV URL, or video file."""
import cv2
import time
import threading
import queue
from typing import Optional


class VideoSource:
    """Threaded frame grabber so slow inference never blocks capture (avoids stale-buffer lag on live streams)."""

    def __init__(self, source: str, buffer_size: int = 2):
        self.source = int(source) if source.isdigit() else source
        self.is_live = isinstance(self.source, int) or str(source).startswith(("rtsp://", "http://", "https://"))
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.q: "queue.Queue" = queue.Queue(maxsize=buffer_size)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                if not self.is_live:
                    self.q.put(None)  # signal EOF for files
                    break
                time.sleep(0.5)
                continue
            if self.is_live and self.q.full():
                try:
                    self.q.get_nowait()  # drop stale frame, keep latest
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self, timeout: float = 5.0) -> Optional["cv2.Mat"]:
        try:
            frame = self.q.get(timeout=timeout)
            return frame
        except queue.Empty:
            return None

    def release(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()
