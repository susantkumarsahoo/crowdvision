"""Density estimation: builds a smoothed heatmap from detection points and
exposes a per-cell density grid for region-level crowd-density stats."""
import numpy as np
import cv2
from typing import List, Tuple


class DensityEstimator:
    def __init__(self, frame_shape: Tuple[int, int], decay: float = 0.95,
                 grid_cells: Tuple[int, int] = (8, 6)):
        h, w = frame_shape
        self.h, self.w = h, w
        self.decay = decay
        self.accum = np.zeros((h, w), dtype=np.float32)
        self.grid_rows, self.grid_cols = grid_cells

    def update(self, points: List[Tuple[int, int]], sigma: int = 25) -> np.ndarray:
        """points: list of (x, y) person anchor points (box centers)."""
        self.accum *= self.decay
        frame_layer = np.zeros((self.h, self.w), dtype=np.float32)
        for x, y in points:
            if 0 <= y < self.h and 0 <= x < self.w:
                frame_layer[y, x] += 1.0
        if points:
            frame_layer = cv2.GaussianBlur(frame_layer, (0, 0), sigmaX=sigma)
        self.accum += frame_layer
        return self.accum

    def heatmap_overlay(self, frame: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        norm = self.accum / (self.accum.max() + 1e-6)
        heat = (norm * 255).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 1 - alpha, heat_color, alpha, 0)

    def grid_density(self) -> np.ndarray:
        """Returns a (rows, cols) grid of people-density scores for
        region-wise reporting without needing explicit zone polygons."""
        gh, gw = self.h // self.grid_rows, self.w // self.grid_cols
        grid = np.zeros((self.grid_rows, self.grid_cols), dtype=np.float32)
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                cell = self.accum[r * gh:(r + 1) * gh, c * gw:(c + 1) * gw]
                grid[r, c] = cell.sum()
        return grid
