"""Drawing helpers: bounding boxes, HUD stats, colour-coded density."""
import cv2
import numpy as np
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:  # avoid importing heavy ultralytics dep just for a type hint
    from core.detector import Detection


def density_color(count: int, low: int = 10, high: int = 40):
    """Green -> Yellow -> Red as count rises (simple linear ramp)."""
    t = max(0.0, min(1.0, (count - low) / max(high - low, 1)))
    b = 0
    g = int(255 * (1 - t))
    r = int(255 * t)
    return (b, g, r)


def draw_detections(frame: np.ndarray, dets: List["Detection"]) -> np.ndarray:
    color = density_color(len(dets))
    for d in dets:
        x1, y1, x2, y2 = d.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    return frame


def draw_hud(frame: np.ndarray, count: int, mode: str, fps: float, avg_count: float) -> np.ndarray:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 40), (20, 20, 20), -1)
    text = f"Count: {count}  (avg {avg_count:.1f})  |  Mode: {mode}  |  FPS: {fps:.1f}"
    cv2.putText(frame, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return frame
