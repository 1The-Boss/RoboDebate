"""JSON-lines run log (owned by B). One event per line, matching shared.schemas.LogEvent.

No third-party imports. Thread-safe. Payloads are serialised with default=str so a stray
non-JSON value never crashes a run.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

KINDS = ("message", "tool_call", "tool_result", "gate", "verdict", "error")


class RunLogger:
    def __init__(self, run_id: str, log_dir: str = "logs", enabled: bool = True) -> None:
        self.run_id = run_id
        self.enabled = enabled
        self.path: Optional[Path] = Path(log_dir) / f"{run_id}.jsonl" if enabled else None
        self._seq = 0
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, node: str, kind: str, payload: Optional[dict] = None) -> dict:
        if kind not in KINDS:
            raise ValueError(f"unknown log kind {kind!r}; expected one of {KINDS}")
        with self._lock:
            record = {
                "run_id": self.run_id,
                "seq": self._seq,
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                "node": node,
                "kind": kind,
                "payload": payload or {},
            }
            self._seq += 1
            if self.path is not None:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, default=str) + "\n")
        return record

    @property
    def log_path(self) -> str:
        return str(self.path) if self.path is not None else ""


def read_log(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
