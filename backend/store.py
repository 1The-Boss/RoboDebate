"""In-memory scenario and result store (owned by A). Thread-safe.

Every tool result is stored under its result_id so agents can cite it as evidence
and agents/gate.py can look it up through the `get_result` tool.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

from backend.planners import clearance_map, shortest_length


@dataclass
class ScenarioRecord:
    scenario: dict
    grid: np.ndarray
    clearance: np.ndarray
    optimal_length: int


class ResultStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scenarios: dict[str, ScenarioRecord] = {}
        self._results: dict[str, dict] = {}
        self._counter = 0

    # scenarios ---------------------------------------------------------
    def register_scenario(self, scenario: dict) -> ScenarioRecord:
        with self._lock:
            existing = self._scenarios.get(scenario["scenario_id"])
            if existing is not None and existing.scenario == scenario:
                return existing
        grid = np.asarray(scenario["grid"], dtype=int)
        optimal = shortest_length(grid, tuple(scenario["start"]), tuple(scenario["goal"]))
        if optimal is None:
            raise ValueError("scenario has no solution")
        record = ScenarioRecord(scenario, grid, clearance_map(grid), int(optimal))
        with self._lock:
            self._scenarios[scenario["scenario_id"]] = record
        return record

    def get_scenario_record(self, scenario_id: str) -> Optional[ScenarioRecord]:
        with self._lock:
            return self._scenarios.get(scenario_id)

    # results -----------------------------------------------------------
    def put(self, kind: str, payload: dict) -> dict:
        """Store `payload` under a fresh id ('res_<kind>_<n>') and return it with result_id first."""
        with self._lock:
            self._counter += 1
            result_id = f"res_{kind}_{self._counter:04d}"
            stored = {"result_id": result_id, **payload}
            self._results[result_id] = stored
        return stored

    def get(self, result_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(result_id)

    def reset(self) -> None:
        """Forget everything (used between evaluation runs and in tests)."""
        with self._lock:
            self._scenarios.clear()
            self._results.clear()
            self._counter = 0


STORE = ResultStore()
