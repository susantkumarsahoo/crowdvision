"""Rolling statistics + periodic report export (JSON/CSV)."""
import json
import time
import os
from collections import deque
from typing import Deque, Dict, List
import pandas as pd


class ReportEngine:
    def __init__(self, output_dir: str, window: int = 300):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.history: Deque[Dict] = deque(maxlen=window)

    def log(self, count: int, mode: str, zones: Dict[str, dict]):
        self.history.append({
            "ts": time.time(),
            "count": count,
            "mode": mode,
            **{f"zone::{k}": v["count"] for k, v in zones.items()},
        })

    def rolling_average(self, n: int = 5) -> float:
        if not self.history:
            return 0.0
        recent = list(self.history)[-n:]
        return sum(r["count"] for r in recent) / len(recent)

    def summary(self) -> Dict:
        if not self.history:
            return {}
        df = pd.DataFrame(self.history)
        return {
            "samples": len(df),
            "avg_count": round(df["count"].mean(), 2),
            "max_count": int(df["count"].max()),
            "min_count": int(df["count"].min()),
            "std_count": round(df["count"].std() or 0.0, 2),
            "peak_time": pd.to_datetime(df.loc[df["count"].idxmax(), "ts"], unit="s").isoformat(),
        }

    def export(self, fmt: str = "json") -> str:
        ts = int(time.time())
        df = pd.DataFrame(self.history)
        path = os.path.join(self.output_dir, f"report_{ts}.{fmt}")
        if fmt == "csv":
            df.to_csv(path, index=False)
        else:
            with open(path, "w") as f:
                json.dump({"summary": self.summary(), "history": list(self.history)}, f, indent=2)
        return path
