"""Trajectory: structured JSONL log of every harness step.

Why this matters: in agentic RL (cf. Kimi-Researcher), the trajectory IS the training
signal. Every (state, action, observation, reward) tuple needs to be captured in a
shape that's loadable later. Even when not training, a clean trace is the difference
between a debuggable agent and a black box.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Trajectory:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    path: Path | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.path is None:
            traces_dir = Path("traces")
            traces_dir.mkdir(exist_ok=True)
            self.path = traces_dir / f"{self.run_id}.jsonl"

    def log(self, event: str, **payload: Any) -> None:
        record = {
            "ts": time.time(),
            "run_id": self.run_id,
            "event": event,
            **payload,
        }
        self.steps.append(record)
        assert self.path is not None
        with self.path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
