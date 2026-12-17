"""Telemetry parsing and deterministic middle-record alignment to video frames."""
import json
from bisect import bisect_left
from math import cos, radians, sin
from pathlib import Path
from typing import Any


def load_records(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if isinstance(payload, dict):
        if isinstance(payload.get("details_headers"), list) and isinstance(payload.get("details_data"), list):
            headers = payload["details_headers"]
            payload = [dict(zip(headers, row)) for row in payload["details_data"]]
        else:
            payload = payload.get("logs", payload.get("data", payload.get("records")))
    if not isinstance(payload, list) or not payload:
        raise ValueError("Telemetry JSON must be a non-empty list (or contain logs/data/records).")
    if not all(isinstance(row, dict) for row in payload):
        raise ValueError("Every telemetry record must be a JSON object.")
    return payload


def generate_synthetic_records(frame_count: int, fps: float, settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Create repeatable, smooth demo telemetry with one sample per video frame."""
    if frame_count <= 0:
        raise ValueError("Video contains no readable frames.")
    latitude = float(settings.get("origin_latitude", 37.4219999))
    longitude = float(settings.get("origin_longitude", -122.0840575))
    altitude = float(settings.get("origin_altitude_m", 30.0))
    speed = float(settings.get("speed_mps", 1.2))
    heading = radians(float(settings.get("heading_degrees", 45.0)))
    latitude_scale = 111_320.0
    longitude_scale = latitude_scale * max(abs(cos(radians(latitude))), 1e-6)
    rows = []
    for frame_index in range(frame_count):
        seconds = frame_index / fps if fps > 0 else float(frame_index)
        distance = speed * seconds
        rows.append({
            "frame_index": frame_index,
            "time": round(seconds * 1000),
            "latitude": latitude + distance * cos(heading) / latitude_scale,
            "longitude": longitude + distance * sin(heading) / longitude_scale,
            "altitude": altitude + 0.4 * sin(seconds / 8.0),
            "synthetic": True,
        })
    return rows


def align_records(records: list[dict[str, Any]], frame_count: int) -> list[dict[str, Any]]:
    """Map each frame to the middle item in its proportional telemetry bucket.

    Buckets partition the full log list across the full video. For 3000 logs and
    300 frames this selects the center record of each 10-record bucket.
    """
    if frame_count <= 0:
        raise ValueError("Video contains no readable frames.")
    count = len(records)
    aligned = []
    for frame_idx in range(frame_count):
        start = (frame_idx * count) // frame_count
        end = ((frame_idx + 1) * count) // frame_count
        if end <= start:  # More frames than logs: reuse the nearest proportional record.
            chosen = min(count - 1, (frame_idx * count) // frame_count)
        else:
            chosen = (start + end - 1) // 2
        aligned.append(records[chosen])
    return aligned


def align_by_elapsed_time(records: list[dict[str, Any]], frame_count: int, fps: float,
                          video_offset_seconds: float, time_key: str = "time") -> list[dict[str, Any]]:
    """Align each frame to the nearest elapsed-time telemetry sample (Parrot time is ms)."""
    if frame_count <= 0 or fps <= 0:
        raise ValueError("Timestamp alignment requires a readable video and valid frame rate.")
    if not all(time_key in row for row in records):
        raise ValueError(f"Telemetry records do not all contain '{time_key}'.")
    log_times = [float(row[time_key]) / 1000 for row in records]
    if any(right < left for left, right in zip(log_times, log_times[1:])):
        raise ValueError("Telemetry elapsed times must be ascending.")
    aligned = []
    for frame_idx in range(frame_count):
        target = video_offset_seconds + frame_idx / fps
        right = bisect_left(log_times, target)
        if right == 0:
            chosen = 0
        elif right == len(log_times):
            chosen = len(log_times) - 1
        else:
            chosen = right - 1 if target - log_times[right - 1] <= log_times[right] - target else right
        aligned.append(records[chosen])
    return aligned


def parse_flight_start(value: str):
    """Parse Parrot's YYYY-MM-DDTHHMMSS±HHMM date or a standard ISO date."""
    from datetime import datetime
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return datetime.strptime(value, "%Y-%m-%dT%H%M%S%z")
