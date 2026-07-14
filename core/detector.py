"""Adaptive person detector.

Sparse crowds -> full-body YOLO detection (more accurate boxes, tracking-friendly).
Dense crowds  -> switches to smaller-stride/head-oriented inference at higher
resolution, since bodies occlude each other but heads remain separable.
"""
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from ultralytics import YOLO

from core.config import DetectorConfig


@dataclass
class Detection:
    box: Tuple[int, int, int, int]   # x1,y1,x2,y2
    conf: float
    mode: str                        # "body" | "head"


class AdaptiveDetector:
    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        self.body_model = YOLO(cfg.model_path)
        # Head model can be the same weights file if a dedicated head-detector
        # isn't available; swap cfg.head_model_path for a crowd-head model
        # (e.g. trained on SCUT-HEAD / CrowdHuman-head) for best dense results.
        self.head_model = YOLO(cfg.head_model_path)
        self._last_count = 0

    def _infer(self, model: YOLO, frame: np.ndarray, imgsz: int) -> List[Detection]:
        results = model.predict(
            frame,
            imgsz=imgsz,
            conf=self.cfg.conf_thres,
            iou=self.cfg.iou_thres,
            classes=[self.cfg.person_class_id],
            device=self.cfg.device,
            verbose=False,
        )[0]
        dets = []
        for b in results.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            dets.append(Detection((x1, y1, x2, y2), float(b.conf[0]), mode="body"))
        return dets

    def _to_head_boxes(self, dets: List[Detection]) -> List[Detection]:
        """Approximate head region from a body box (top ~22% of body height)."""
        heads = []
        for d in dets:
            x1, y1, x2, y2 = d.box
            h = y2 - y1
            hy2 = y1 + max(int(h * 0.22), 8)
            heads.append(Detection((x1, y1, x2, hy2), d.conf, mode="head"))
        return heads

    def detect(self, frame: np.ndarray) -> Tuple[List[Detection], str]:
        """Runs body pass first (cheap at base imgsz); if the resulting count
        exceeds the dense-crowd threshold, re-runs at higher resolution and
        reports head-approximated boxes which handle occlusion better for
        density/counting purposes."""
        body_dets = self._infer(self.body_model, frame, self.cfg.imgsz)

        if len(body_dets) < self.cfg.dense_switch_threshold:
            self._last_count = len(body_dets)
            return body_dets, "body"

        dense_dets = self._infer(self.head_model, frame, self.cfg.high_density_imgsz)
        head_dets = self._to_head_boxes(dense_dets) if dense_dets else self._to_head_boxes(body_dets)
        self._last_count = len(head_dets)
        return head_dets, "head"

    @property
    def last_count(self) -> int:
        return self._last_count
