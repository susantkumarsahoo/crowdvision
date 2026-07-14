"""CrowdVision pipeline: glues video source -> detection -> density ->
regions -> visualization -> reporting. One frame at a time, so it can be
driven by a CLI loop, a FastAPI streaming endpoint, or a Streamlit app."""
import time
from typing import Optional, Dict, Tuple
import numpy as np

from core.config import AppConfig
from core.video_source import VideoSource
from core.detector import AdaptiveDetector
from core.density import DensityEstimator
from core.regions import RegionAnalyzer
from core.visualizer import draw_detections, draw_hud
from core.report import ReportEngine


class CrowdPipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.source = VideoSource(cfg.source)
        self.detector = AdaptiveDetector(cfg.detector)
        self.regions = RegionAnalyzer(cfg.zones)
        self.reporter = ReportEngine(cfg.output_dir)
        self.density: Optional[DensityEstimator] = None
        self._counts_window = []
        self._last_report_t = time.time()

    def _ensure_density(self, frame: np.ndarray):
        if self.density is None:
            h, w = frame.shape[:2]
            self.density = DensityEstimator((h, w), decay=self.cfg.heatmap_decay)

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        t0 = time.time()
        self._ensure_density(frame)

        dets, mode = self.detector.detect(frame)
        centers = [((d.box[0] + d.box[2]) // 2, (d.box[1] + d.box[3]) // 2) for d in dets]

        self.density.update(centers)
        zone_stats = self.regions.analyze(centers)

        count = len(dets)
        self._counts_window.append(count)
        self._counts_window = self._counts_window[-self.cfg.smoothing_window:]
        avg_count = sum(self._counts_window) / len(self._counts_window)

        vis = frame.copy()
        vis = draw_detections(vis, dets)
        vis = self.regions.draw(vis, zone_stats)
        fps = 1.0 / max(time.time() - t0, 1e-6)
        vis = draw_hud(vis, count, mode, fps, avg_count)

        self.reporter.log(count, mode, zone_stats)
        if time.time() - self._last_report_t > self.cfg.report_interval_sec:
            self.reporter.export("json")
            self._last_report_t = time.time()

        meta = {
            "count": count,
            "avg_count": round(avg_count, 2),
            "mode": mode,
            "fps": round(fps, 2),
            "zones": zone_stats,
            "grid_density": self.density.grid_density().tolist(),
        }
        return vis, meta

    def heatmap_frame(self, frame: np.ndarray) -> np.ndarray:
        self._ensure_density(frame)
        return self.density.heatmap_overlay(frame, alpha=self.cfg.heatmap_alpha)

    def run_loop(self, on_frame=None, max_frames: Optional[int] = None):
        """Blocking loop for CLI usage. `on_frame(vis, meta)` callback optional."""
        n = 0
        try:
            while True:
                frame = self.source.read()
                if frame is None:
                    break
                vis, meta = self.process_frame(frame)
                if on_frame:
                    on_frame(vis, meta)
                n += 1
                if max_frames and n >= max_frames:
                    break
        finally:
            self.source.release()
            self.reporter.export("json")
