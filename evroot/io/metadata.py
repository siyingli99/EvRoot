from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class EventStreamMetadata:
    width: int
    height: int
    start_time: float
    end_time: float
    method: str
    scene_name: str
    checkpoint: str
    contrast_positive: float
    contrast_negative: float
    config_hash: str = ""
    git_commit: str = ""
    event_count: int = 0
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_hdf5_attrs(self) -> Dict[str, Any]:
        d = {
            "width": self.width,
            "height": self.height,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "method": self.method,
            "scene_name": self.scene_name,
            "checkpoint": self.checkpoint,
            "contrast_positive": self.contrast_positive,
            "contrast_negative": self.contrast_negative,
            "config_hash": self.config_hash,
            "git_commit": self.git_commit,
            "event_count": self.event_count,
        }
        return d

    def to_json(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


# Alias expected by tests / public API
EventMetadata = EventStreamMetadata


def config_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def try_git_commit(cwd: Optional[Path] = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"
