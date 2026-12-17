"""Small deterministic rule engine for demo security and safety alerts."""
from collections import defaultdict
from typing import Any


_SEVERITY_ALIASES = {"critical": "high", "info": "low"}
_VALID_SEVERITIES = {"high", "medium", "low"}


class AlertEngine:
    def __init__(self, rules: list[dict[str, Any]]):
        self.rules = rules
        for rule in rules:
            severity = str(rule.get("severity", "low")).strip().lower()
            severity = _SEVERITY_ALIASES.get(severity, severity)
            if severity not in _VALID_SEVERITIES:
                raise ValueError(
                    f"Alert rule {rule.get('id', '<unnamed>')!r} has invalid severity "
                    f"{severity!r}; use high, medium, or low."
                )
        self.counts: dict[tuple[str, int], int] = defaultdict(int)
        self.fired: set[tuple[str, int]] = set()

    def evaluate(self, detections: list[dict[str, Any]], frame_index: int,
                 timestamp: str) -> list[dict[str, Any]]:
        alerts = []
        seen = set()
        for detection in detections:
            class_name = detection["class_name"].lower()
            track_id = detection.get("track_id")
            if track_id is None:
                continue
            for rule in self.rules:
                classes = {str(name).lower() for name in rule.get("class_names", [])}
                if classes and class_name not in classes:
                    continue
                rule_id = str(rule.get("id", "object_detected"))
                key = (rule_id, int(track_id))
                seen.add(key)
                self.counts[key] += 1
                trigger = rule.get("trigger", "detected")
                threshold = max(1, int(rule.get("consecutive_frames", 1)))
                should_fire = trigger == "detected" or (
                    trigger == "consecutive_frames" and self.counts[key] >= threshold
                )
                if not should_fire or key in self.fired:
                    continue
                self.fired.add(key)
                alerts.append({
                    "rule_id": rule_id,
                    "severity": self._severity(rule),
                    "message": rule.get("message", f"{detection['class_name']} detected"),
                    "class_name": detection["class_name"],
                    "track_id": int(track_id),
                    "frame_index": frame_index,
                    "alert_time": timestamp,
                })
        for key in list(self.counts):
            if key not in seen:
                self.counts[key] = 0
        return alerts

    @staticmethod
    def _severity(rule: dict[str, Any]) -> str:
        severity = str(rule.get("severity", "low")).strip().lower()
        return _SEVERITY_ALIASES.get(severity, severity)
