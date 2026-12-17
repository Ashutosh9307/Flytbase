"""LangGraph orchestration for the surveillance processing agents.

The nodes are deterministic specialist agents. Model decisions are produced by
YOLO and the configured activity rules; LangGraph controls data flow and state.
"""
import json
import os
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

import cv2
from langgraph.graph import END, StateGraph

from .activity import ActivityEstimator
from .alerts import AlertEngine
from .config import load_config
from .storage import EventStore, event_time
from .telemetry import (align_by_elapsed_time, align_records, generate_synthetic_records,
                        load_records, parse_flight_start)


class SurveillanceState(TypedDict, total=False):
    config_path: str
    config: dict[str, Any]
    records: list[dict[str, Any]]
    telemetry_by_frame: list[dict[str, Any]]
    video_path: Path
    output_dir: Path
    evidence_dir: Path
    frame_count: int
    fps: float
    events: list[dict[str, Any]]
    event_count: int
    candidate_events: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    frame_index_path: Path


def _save_json_artifact(task: tuple[dict[str, Any], str, str, dict[str, Any]]) -> str:
    """Upload one JSON artifact in a worker process."""
    config, category, filename, payload = task
    return EventStore(config).save_json(category, filename, payload)


def _video_creation_time(video_path: Path):
    try:
        raw = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        return datetime.fromisoformat(raw.replace("Z", "+00:00")) if raw else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def telemetry_agent(state: SurveillanceState) -> dict[str, Any]:
    """Load run inputs and align each video frame with a telemetry sample."""
    config = load_config(state["config_path"])
    settings = config["pipeline"]
    video_path = Path(settings["video_path"])
    telemetry_settings = config["telemetry"]
    synthetic = telemetry_settings.get("mode", "file") == "synthetic"
    log_path = None if synthetic else Path(settings["logs_path"])
    for path in (video_path, log_path):
        if path is not None and not path.exists():
            raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    if synthetic:
        records = generate_synthetic_records(frame_count, fps, telemetry_settings)
        telemetry = records
        output_dir = Path(settings.get("output_dir", "data/output"))
        output_dir.mkdir(parents=True, exist_ok=True)
        telemetry_path = output_dir / "synthetic_telemetry.json"
        with telemetry_path.open("w", encoding="utf-8") as stream:
            json.dump(records, stream, indent=2)
        print(f"[telemetry_agent] generated {len(records)} synthetic frame samples: {telemetry_path}")
    else:
        records = load_records(log_path)
        offset = settings.get("video_start_offset_seconds")
        if offset is None:
            capture_time = _video_creation_time(video_path)
            with log_path.open(encoding="utf-8") as stream:
                log_meta = json.load(stream)
            log_start_value = settings.get("log_start_time", log_meta.get("date"))
            if capture_time is not None and log_start_value:
                log_start = parse_flight_start(log_start_value)
                if log_start.tzinfo is None:
                    log_start = log_start.replace(tzinfo=capture_time.tzinfo)
                offset = (capture_time - log_start).total_seconds()
        if offset is not None and records and "time" in records[0]:
            telemetry = align_by_elapsed_time(records, frame_count, fps, float(offset))
            print(f"[telemetry_agent] timestamp aligned; video offset={float(offset):.3f}s")
        else:
            telemetry = align_records(records, frame_count)
            print("[telemetry_agent] start offset unavailable; using proportional alignment")
    output_dir = Path(settings.get("output_dir", "data/output"))
    evidence_dir = Path(config.get("storage", {}).get("local_dir", output_dir / "evidence"))
    evidence_dir.mkdir(parents=True, exist_ok=True)
    return {"config": config, "records": records, "telemetry_by_frame": telemetry,
            "video_path": video_path, "output_dir": output_dir, "evidence_dir": evidence_dir,
            "frame_count": frame_count, "fps": fps}


def detection_tracking_agent(state: SurveillanceState) -> dict[str, Any]:
    """Detect, frame-index, and evaluate configured alerts in one ordered pass."""
    from ultralytics import YOLO

    settings = state["config"]["pipeline"]
    output_dir = state["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_index_path = output_dir / "frames.jsonl"
    alerts_path = output_dir / "alerts.jsonl"
    estimator = ActivityEstimator(state["config"].get("activities", {}))
    alert_engine = AlertEngine(state["config"].get("alerts", {}).get("rules", []))
    store = EventStore(state["config"])
    model = YOLO(settings["model_path"])
    names = model.names
    stride = max(1, int(settings.get("frame_stride", 1)))
    device = settings.get("device", "auto")
    if state["config"].get("database", {}).get("enabled", False):
        store.initialize_database()
    cap = cv2.VideoCapture(str(state["video_path"]))
    candidate_events = []
    alerts = []
    frame_idx = 0
    try:
        with frame_index_path.open("w", encoding="utf-8") as frame_stream, \
             alerts_path.open("w", encoding="utf-8") as alert_stream, \
             store.live_sql_writer() as sql_writer:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_time = _frame_time(frame_idx, state["fps"])
                detections = []
                result = None
                if frame_idx % stride == 0:
                    result = model.track(frame, persist=True,
                        conf=float(settings.get("confidence", .35)),
                        iou=float(settings.get("iou", .45)),
                        device=None if device == "auto" else device,
                        tracker=settings.get("tracker", "botsort.yaml"), verbose=False)[0]
                    boxes = result.boxes
                    if boxes is not None:
                        for i, coords in enumerate(boxes.xyxy.cpu().tolist()):
                            class_id = int(boxes.cls[i].item())
                            track_id = int(boxes.id[i].item()) if boxes.id is not None else None
                            detections.append({"box": [float(v) for v in coords],
                                "class_name": str(names[class_id]), "track_id": track_id,
                                "confidence": float(boxes.conf[i].item())})
                telemetry = state["telemetry_by_frame"][frame_idx]
                image_url = None
                img_id = None
                if detections:
                    image_path = state["evidence_dir"] / f"frame_{frame_idx:08d}.jpg"
                    if not cv2.imwrite(str(image_path), result.plot()):
                        raise OSError(f"Could not save detected frame image {image_path}")
                    img_id, image_url = store.save_image(image_path)
                    # Make the S3 URI immediately discoverable by img_id in SQL.
                    sql_writer.persist_image_link(img_id, image_url)
                    store.save_json("frames", f"frame_{frame_idx:08d}.json", {
                        "frame_index": frame_idx, "frame_time": frame_time,
                        "detections": detections, "telemetry": telemetry,
                        "img_id": img_id, "image_url": image_url,
                    })
                frame_record = {"frame_index": frame_idx, "frame_time": frame_time,
                    "detections": detections, "telemetry": telemetry,
                    "img_id": img_id, "image_url": image_url,
                    "sampled": frame_idx % stride == 0}
                frame_stream.write(json.dumps(frame_record, default=str) + "\n")
                frame_events = []
                if detections:
                    for activity in estimator.estimate(detections):
                        event = {**activity, "frame_index": frame_idx,
                            "event_time": frame_time, "telemetry": telemetry,
                            "latitude": _telemetry_value(telemetry, "latitude"),
                            "longitude": _telemetry_value(telemetry, "longitude"),
                            "altitude": _telemetry_value(telemetry, "altitude"),
                            "image_url": image_url}
                        candidate_events.append(event)
                        frame_events.append(event)
                frame_alerts = alert_engine.evaluate(detections, frame_idx, frame_time) if frame_idx % stride == 0 else []
                for alert in frame_alerts:
                    alert["image_url"] = image_url
                    alert["telemetry"] = telemetry
                    alert["latitude"] = _telemetry_value(telemetry, "latitude")
                    alert["longitude"] = _telemetry_value(telemetry, "longitude")
                    alert["altitude"] = _telemetry_value(telemetry, "altitude")
                    store.save_json("alerts", f"{alert['rule_id']}_{frame_idx:08d}.json", alert)
                    alert_stream.write(json.dumps(alert, default=str) + "\n")
                    alerts.append(alert)
                sql_writer.persist_frame(frame_record, frame_events, frame_alerts)
                frame_idx += 1
    finally:
        cap.release()
    print(f"[detection_tracking_agent] indexed {frame_idx} frames; {len(alerts)} alert(s)")
    return {"candidate_events": candidate_events, "alerts": alerts,
            "frame_index_path": frame_index_path}


def _frame_time(frame_index: int, fps: float) -> str:
    total_ms = int(frame_index * 1000 / fps) if fps > 0 else frame_index * 1000
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def activity_agent(state: SurveillanceState) -> dict[str, Any]:
    """Pass forward event candidates estimated during ordered frame tracking."""
    events = state.get("candidate_events", [])
    print(f"[activity_agent] estimated {len(events)} activity events")
    return {"events": events}


def _telemetry_value(row: dict[str, Any], key: str):
    aliases = {"latitude": ("latitude", "lat"), "longitude": ("longitude", "lon", "lng"),
               "altitude": ("altitude", "alt", "altitude_m")}
    return next((row.get(alias) for alias in aliases[key] if row.get(alias) is not None), None)


def evidence_agent(state: SurveillanceState) -> dict[str, Any]:
    """Attach activity context to indexed frame evidence."""
    print(f"[evidence_agent] linked evidence for {len(state['events'])} activity event(s)")
    return {"events": state["events"]}


def persistence_agent(state: SurveillanceState) -> dict[str, Any]:
    """Finalize end-of-run JSONL/S3 artifacts after live SQL frame persistence."""
    store = EventStore(state["config"])
    output = state["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    event_file = output / "events.jsonl"
    artifacts = [(state["config"], "events",
                  f"event_{event['frame_index']:08d}_{event['track_id']}_{event['activity']}.json", event)
                 for event in state["events"]]
    if artifacts and state["config"].get("storage", {}).get("backend", "local") == "aws":
        workers = min(4, os.cpu_count() or 1, len(artifacts))
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            list(pool.map(_save_json_artifact, artifacts, chunksize=1))
    else:
        for _, category, filename, payload in artifacts:
            store.save_json(category, filename, payload)
    with event_file.open("w", encoding="utf-8") as stream:
        for event in state["events"]:
            stream.write(json.dumps(event, default=str) + "\n")
    frame_count = 0
    for batch in _jsonl_batches(state["frame_index_path"], 500):
        frame_count += len(batch)
    print(f"[persistence_agent] stored {frame_count} indexed frames, {len(state['events'])} events, "
          f"and {len(state.get('alerts', []))} alerts")
    return {"event_count": len(state["events"])}


def _jsonl_batches(path: Path, batch_size: int):
    batch = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                batch.append(json.loads(line))
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def build_workflow():
    """Build the ordered LangGraph state graph used by the CLI."""
    graph = StateGraph(SurveillanceState)
    graph.add_node("telemetry_agent", telemetry_agent)
    graph.add_node("detection_tracking_agent", detection_tracking_agent)
    graph.add_node("activity_agent", activity_agent)
    graph.add_node("evidence_agent", evidence_agent)
    graph.add_node("persistence_agent", persistence_agent)
    graph.set_entry_point("telemetry_agent")
    graph.add_edge("telemetry_agent", "detection_tracking_agent")
    graph.add_edge("detection_tracking_agent", "activity_agent")
    graph.add_edge("activity_agent", "evidence_agent")
    graph.add_edge("evidence_agent", "persistence_agent")
    graph.add_edge("persistence_agent", END)
    return graph.compile()


def run_workflow(config_path: str) -> int:
    result = build_workflow().invoke({"config_path": config_path})
    return int(result.get("event_count", 0))
