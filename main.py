"""CLI entry point.

Examples:
  python main.py --source 0                       # webcam
  python main.py --source rtsp://ip:554/stream     # CCTV/IP cam
  python main.py --source video.mp4 --no-display   # recorded file, headless
  python main.py --config configs/example.yaml
"""
import argparse
import cv2
import os

from core.config import AppConfig
from core.pipeline import CrowdPipeline


def main():
    ap = argparse.ArgumentParser(description="CrowdVision - crowd counting pipeline")
    ap.add_argument("--source", default=None, help="0 for webcam, RTSP/HTTP URL, or file path")
    ap.add_argument("--config", default=None, help="YAML config path (overrides --source if set)")
    ap.add_argument("--no-display", action="store_true", help="Run headless (no cv2 window)")
    ap.add_argument("--save", default=None, help="Path to save annotated output video (.mp4)")
    ap.add_argument("--show-heatmap", action="store_true", help="Show heatmap window alongside boxes")
    args = ap.parse_args()

    cfg = AppConfig.from_yaml(args.config) if args.config else AppConfig()
    if args.source:
        cfg.source = args.source

    pipeline = CrowdPipeline(cfg)
    writer = None

    def on_frame(vis, meta):
        nonlocal writer
        print(f"count={meta['count']:>4} avg={meta['avg_count']:>6} mode={meta['mode']:<4} fps={meta['fps']}")
        if args.save:
            if writer is None:
                h, w = vis.shape[:2]
                os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
            writer.write(vis)
        if not args.no_display:
            cv2.imshow("CrowdVision", vis)
            if args.show_heatmap:
                cv2.imshow("Heatmap", pipeline.heatmap_frame(vis))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

    try:
        pipeline.run_loop(on_frame=on_frame)
    except KeyboardInterrupt:
        pass
    finally:
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
