"""Summarize measured application-level timings exported from a task."""
import argparse
import json
import math
from pathlib import Path
from urllib.request import urlopen


def describe(samples):
    if not samples:
        return {"samples": 0}
    ordered = sorted(samples)
    return {
        "samples": len(ordered),
        "p50_ms": ordered[math.ceil(len(ordered) * 0.5) - 1],
        "p95_ms": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "max_ms": ordered[-1],
    }


def rates(frames):
    duration = (frames[-1]["timestamp"] - frames[0]["timestamp"]) if len(frames) > 1 else 0
    return round(1000 * (len(frames) - 1) / duration, 2) if duration > 0 else None


def summarize(history):
    ego, background = history["ego"], history["background"]
    elapsed = [
        frame["received_timestamp"] - frame["ego_timestamp"] for frame in background
        if "ego_timestamp" in frame
    ]
    return {
        "ego_hz": rates(ego), "background_hz": rates(background),
        "ego_to_background_commit_ms": describe([delay for delay in elapsed if delay >= 0]),
        "negative_delay_samples": sum(delay < 0 for delay in elapsed),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--limit", type=int, default=18000)
    parser.add_argument("--output", type=Path, help="Optional file for the exported raw history")
    args = parser.parse_args()
    url = f"{args.url.rstrip('/')}/api/tasks/{args.task_id}/history?limit={args.limit}"
    with urlopen(url, timeout=10) as response:
        history = json.load(response)
    if args.output:
        args.output.write_text(json.dumps(history, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summarize(history), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
