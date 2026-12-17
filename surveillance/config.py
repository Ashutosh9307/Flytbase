from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    for section in ("pipeline", "telemetry", "activities", "storage", "database"):
        config.setdefault(section, {})
    required = ["video_path", "model_path"]
    if config["telemetry"].get("mode", "file") != "synthetic":
        required.append("logs_path")
    missing = [key for key in required if not config["pipeline"].get(key)]
    if missing:
        raise ValueError(f"Missing pipeline config value(s): {', '.join(missing)}")
    return config
