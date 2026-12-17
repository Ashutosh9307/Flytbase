"""Simple, explainable image-space activity estimation; calibrate per camera."""
from collections import defaultdict, deque
from math import hypot
from typing import Any


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


class ActivityEstimator:
    def __init__(self, settings: dict[str, Any]):
        self.primary = {str(x).lower() for x in settings.get("primary_classes", [])}
        self.context = {str(x).lower() for x in settings.get("context_classes", [])}
        self.relationships = settings.get("relationships", [])
        for relationship in self.relationships:
            self.context.update(str(x).lower() for x in relationship.get("context_classes", []))
        self.proximity = float(settings.get("proximity_px", 120))
        self.approach_delta = float(settings.get("approach_delta_px", 3))
        self.labels = settings.get("labels", {})
        self.history = defaultdict(lambda: deque(maxlen=int(settings.get("history_frames", 12))))
        self.last_context_distance: dict[tuple[int, str], float] = {}

    def estimate(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        contexts = [d for d in detections if d["class_name"].lower() in self.context]
        events = []
        for target in detections:
            name = target["class_name"].lower()
            if name not in self.primary or target.get("track_id") is None:
                continue
            track_id = int(target["track_id"])
            point = center(target["box"])
            path = self.history[track_id]
            path.append(point)
            event_count = len(events)
            for obj in contexts:
                if obj is target or (track_id is not None and obj.get("track_id") == track_id):
                    continue
                context_name = obj["class_name"].lower()
                distance = hypot(point[0] - center(obj["box"])[0], point[1] - center(obj["box"])[1])
                key = (track_id, context_name)
                previous = self.last_context_distance.get(key)
                self.last_context_distance[key] = distance
                near = distance <= self.proximity
                approaching = previous is not None and previous - distance >= self.approach_delta
                # An overlap is a stronger cue than center proximity for large boxes.
                a, b = target["box"], obj["box"]
                overlap = a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]
                if self.relationships:
                    for relationship in self.relationships:
                        primary_names = {str(x).lower() for x in relationship.get("primary_classes", [])}
                        context_names = {str(x).lower() for x in relationship.get("context_classes", [])}
                        if name not in primary_names or context_name not in context_names:
                            continue
                        condition = relationship.get("condition", "overlap")
                        matched = {
                            "overlap": overlap,
                            "proximity": near or overlap,
                            "approaching": near and approaching,
                        }.get(condition)
                        if matched is None:
                            raise ValueError(
                                f"Unknown activity relationship condition {condition!r}; "
                                "use overlap, proximity, or approaching."
                            )
                        if not matched:
                            continue
                        events.append({
                            "activity": relationship.get("label", "object_interaction"),
                            "track_id": track_id,
                            "primary_class": target["class_name"],
                            "context_class": obj["class_name"],
                            "distance_px": round(distance, 2),
                            "approaching": approaching,
                            "overlap": overlap,
                        })
                    continue
                if not (near or overlap):
                    continue
                label = self.labels.get(context_name, f"near_{context_name}")
                if context_name == "road":
                    if not approaching:
                        continue
                    label = self.labels.get("road", "crossing_road")
                elif not overlap and context_name != "road":
                    continue
                events.append({"activity": label, "track_id": track_id,
                               "primary_class": target["class_name"],
                               "context_class": obj["class_name"],
                               "distance_px": round(distance, 2),
                               "approaching": approaching, "overlap": overlap})
            if len(events) == event_count:
                events.append({"activity": self.labels.get("default", f"{name}_detected"),
                               "track_id": track_id,
                               "primary_class": target["class_name"],
                               "context_class": None, "distance_px": None,
                               "approaching": False, "overlap": False})
        return events
