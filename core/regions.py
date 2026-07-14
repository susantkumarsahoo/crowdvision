"""Zone-based (region-wise) crowd analysis using point-in-polygon tests."""
from typing import List, Tuple, Dict
import cv2
import numpy as np

from core.config import Zone


class RegionAnalyzer:
    def __init__(self, zones: List[Zone]):
        self.zones = zones

    def analyze(self, points: List[Tuple[int, int]]) -> Dict[str, dict]:
        results = {}
        for zone in self.zones:
            poly = np.array(zone.polygon, dtype=np.int32)
            count = sum(
                1 for p in points
                if cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0
            )
            area_px = cv2.contourArea(poly) or 1
            results[zone.name] = {
                "count": count,
                "density_per_1000px2": round(count / area_px * 1000, 4),
                "over_capacity": bool(zone.capacity and count > zone.capacity),
                "capacity": zone.capacity,
            }
        return results

    def draw(self, frame: np.ndarray, results: Dict[str, dict]) -> np.ndarray:
        for zone in self.zones:
            poly = np.array(zone.polygon, dtype=np.int32)
            info = results.get(zone.name, {})
            color = (0, 0, 255) if info.get("over_capacity") else (0, 200, 255)
            cv2.polylines(frame, [poly], True, color, 2)
            x, y = poly[0]
            label = f"{zone.name}: {info.get('count', 0)}"
            cv2.putText(frame, label, (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame
