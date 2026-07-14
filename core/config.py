"""Central configuration for CrowdVision."""
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import yaml


@dataclass
class Zone:
    name: str
    polygon: List[Tuple[int, int]]          # pixel coords
    capacity: Optional[int] = None           # alert threshold


@dataclass
class DetectorConfig:
    model_path: str = "yolov8n.pt"           # body model (fast, general)
    head_model_path: str = "yolov8n.pt"      # swap for a head-trained weight if available
    conf_thres: float = 0.35
    iou_thres: float = 0.45
    device: str = "cpu"                      # "cuda:0" if available
    imgsz: int = 640
    person_class_id: int = 0                 # COCO 'person'
    dense_switch_threshold: int = 25         # switch body->head mode above this count
    high_density_imgsz: int = 960            # upscale inference for dense scenes


@dataclass
class AppConfig:
    source: str = "0"                        # "0" webcam, rtsp://..., or file path
    output_dir: str = "outputs"
    fps_limit: int = 15
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    zones: List[Zone] = field(default_factory=list)
    heatmap_decay: float = 0.95
    heatmap_alpha: float = 0.45
    report_interval_sec: int = 60
    smoothing_window: int = 5                # frames for rolling count average

    @staticmethod
    def from_yaml(path: str) -> "AppConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        det = DetectorConfig(**raw.get("detector", {}))
        zones = [Zone(**z) for z in raw.get("zones", [])]
        raw.pop("detector", None)
        raw.pop("zones", None)
        return AppConfig(detector=det, zones=zones, **raw)
