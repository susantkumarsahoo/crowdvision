# CrowdVision — Production Crowd Counting System

A modular, all-Python computer-vision system for real-time crowd counting on
webcams, IP/CCTV/RTSP streams, and recorded video files. Detects people,
adapts between full-body and head-based detection as density rises, produces
bounding boxes, heatmaps, region-wise counts, and statistical reports, and
serves it all via a REST/streaming API and a live dashboard.

## Architecture

```
crowdvision/
├── core/
│   ├── config.py        # AppConfig / DetectorConfig / Zone (YAML-driven)
│   ├── video_source.py  # Threaded reader: webcam / RTSP / file, unified
│   ├── detector.py      # AdaptiveDetector: body↔head switch by density
│   ├── density.py       # Gaussian-kernel heatmap + grid density
│   ├── regions.py       # Polygon zone counting (region-wise analysis)
│   ├── visualizer.py    # Boxes, HUD, colour-coded density
│   ├── report.py        # Rolling stats, JSON/CSV export
│   └── pipeline.py       # Orchestrates all of the above, frame by frame
├── api/server.py        # FastAPI: /start /stop /count /report /stream
├── dashboard/app.py      # Streamlit live dashboard (consumes the API)
├── configs/example.yaml # Sample config incl. zones/capacities
└── main.py               # CLI runner (webcam/RTSP/file, headless or windowed)
```

Each stage is a swappable module: replace `detector.py`'s head-model weights
with a crowd-trained model (e.g. trained on CrowdHuman/SCUT-HEAD) for
higher-density venues, add zones via YAML, or point the same `CrowdPipeline`
at either a CLI loop, the API, or a batch script over a video file.

## How adaptive detection works

1. Every frame runs a fast full-body YOLO pass at base resolution.
2. If the count is below `dense_switch_threshold` (default 25), body boxes
   are used directly — accurate boxes, good for tracking/analytics.
3. Above that threshold, the pipeline re-runs inference at a higher
   resolution and approximates head regions from the top of each body box
   (or a dedicated head-detector model if configured). Heads stay separable
   under occlusion where full bodies overlap, which keeps counts accurate in
   dense crowds.

## Install

```bash
pip install -r requirements.txt
# First run auto-downloads yolov8n.pt via ultralytics (needs network once).
```

## Run — CLI

```bash
python main.py --source 0                          # webcam
python main.py --source rtsp://user:pass@ip:554/live1.sdp
python main.py --source ./footage.mp4 --no-display --save out.mp4
python main.py --config configs/example.yaml --show-heatmap
```

## Run — API + Dashboard

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
streamlit run dashboard/app.py
```

REST endpoints:
- `POST /start {"source": "0"}` — start a stream
- `GET  /stream` — live MJPEG feed with boxes/zones drawn
- `GET  /count` — latest count, avg, mode, fps, zone breakdown, density grid
- `GET  /report` — rolling statistical summary
- `POST /stop` — stop the stream

## Configuration

Edit `configs/example.yaml` (or write your own) to set the source, detector
thresholds, device (`cpu`/`cuda:0`), and zone polygons with per-zone
capacity alerts (`over_capacity` flips true in `/count` and turns the zone
outline red).

## Notes for production deployment

- Set `detector.device: "cuda:0"` on a GPU host for real-time throughput.
- `VideoSource` runs capture on its own thread and drops stale frames for
  live sources, so inference latency never causes the displayed feed to lag.
- Swap `head_model_path` for a dedicated head-detection checkpoint for best
  accuracy in genuinely dense scenes (the body-box top-crop is a solid
  fallback but a trained head model will outperform it).
- Each module (`detector`, `density`, `regions`, `report`) has no dependency
  on the others' internals beyond simple data types — swap YOLO for another
  detector, or the heatmap for a CNN-based density map (e.g. CSRNet), by
  reimplementing just that file's public interface.
