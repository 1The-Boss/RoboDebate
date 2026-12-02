"""Tool logic behind the MCP server (owned by A).

Plain functions returning JSON-serializable dicts, so they can be tested without MCP.
Any tool may return {"error": {"code": ..., "message": ...}} instead of a result
(see contracts.md section 4).
"""
from __future__ import annotations

from typing import Optional

from backend.planners import astar, dijkstra_penalised
from backend.scenario import generate_scenario
from backend.store import STORE, ResultStore
from backend.verifier import normalize_path, verify_path as _verify
from shared.constants import DEFAULT_COLS, DEFAULT_DENSITY, DEFAULT_ROWS


def _error(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


def _record_or_error(scenario_id: str, store: ResultStore):
    rec = store.get_scenario_record(scenario_id)
    if rec is None:
        return None, _error("SCENARIO_NOT_FOUND", f"No scenario {scenario_id!r}. Call get_scenario first.")
    return rec, None


def _cells(path) -> list[list[int]]:
    return [[int(r), int(c)] for r, c in path]


def get_scenario(
    seed: int,
    rows: int = DEFAULT_ROWS,
    cols: int = DEFAULT_COLS,
    density: float = DEFAULT_DENSITY,
    store: ResultStore = STORE,
) -> dict:
    try:
        scenario = generate_scenario(int(seed), int(rows), int(cols), float(density))
        store.register_scenario(scenario)
    except (ValueError, TypeError) as exc:
        return _error("INVALID_ARGUMENT", str(exc))
    return scenario


def plan_astar(scenario_id: str, heuristic_weight: float = 1.0, store: ResultStore = STORE) -> dict:
    rec, err = _record_or_error(scenario_id, store)
    if err:
        return err
    try:
        res = astar(rec.grid, rec.scenario["start"], rec.scenario["goal"], float(heuristic_weight), rec.clearance)
    except ValueError as exc:
        return _error("INVALID_ARGUMENT", str(exc))
    return store.put("astar", {
        "tool": "plan_astar",
        "scenario_id": scenario_id,
        "params": {"heuristic_weight": float(heuristic_weight)},
        "found": res["found"],
        "path": _cells(res["path"]),
        "length": int(res["length"]),
        "cost": round(float(res["cost"]), 4),
        "nodes_expanded": int(res["nodes_expanded"]),
        "within_budget": None,
    })


def plan_dijkstra(
    scenario_id: str,
    lam: float,
    length_budget: Optional[int] = None,
    store: ResultStore = STORE,
) -> dict:
    rec, err = _record_or_error(scenario_id, store)
    if err:
        return err
    if length_budget is not None and int(length_budget) < 0:
        return _error("INVALID_ARGUMENT", "length_budget must be >= 0")
    try:
        res = dijkstra_penalised(
            rec.grid, rec.scenario["start"], rec.scenario["goal"], float(lam),
            None if length_budget is None else int(length_budget), rec.clearance,
            enforce_budget=True,
        )
    except ValueError as exc:
        return _error("INVALID_ARGUMENT", str(exc))
    return store.put("dijkstra", {
        "tool": "plan_dijkstra",
        "scenario_id": scenario_id,
        "params": {"lam": float(lam), "length_budget": None if length_budget is None else float(length_budget)},
        "found": res["found"],
        "path": _cells(res["path"]),
        "length": int(res["length"]),
        "cost": round(float(res["cost"]), 4),
        "nodes_expanded": int(res["nodes_expanded"]),
        "within_budget": res["within_budget"],
    })


def verify_path(scenario_id: str, path, store: ResultStore = STORE) -> dict:
    rec, err = _record_or_error(scenario_id, store)
    if err:
        return err
    try:
        result = _verify(rec.scenario, path, rec.clearance, rec.optimal_length)
    except ValueError as exc:
        return _error("INVALID_ARGUMENT", str(exc))
    return store.put("verify", result)


def compare_paths(scenario_id: str, path_a, path_b, store: ResultStore = STORE) -> dict:
    rec, err = _record_or_error(scenario_id, store)
    if err:
        return err
    try:
        normalize_path(path_a)
        normalize_path(path_b)
    except ValueError as exc:
        return _error("INVALID_ARGUMENT", str(exc))
    a = verify_path(scenario_id, path_a, store)
    b = verify_path(scenario_id, path_b, store)

    def winner(x: float, y: float, higher_is_better: bool) -> str:
        if x == y:
            return "tie"
        return "a" if (x > y) == higher_is_better else "b"

    def safer() -> str:
        """Higher min_clearance wins; on a tie, fewer cells below the safety margin wins."""
        first = winner(a["min_clearance"], b["min_clearance"], higher_is_better=True)
        if first != "tie":
            return first
        return winner(a["cells_below_margin"], b["cells_below_margin"], higher_is_better=False)

    return store.put("compare", {
        "scenario_id": scenario_id,
        "a_verify_ref": a["result_id"],
        "b_verify_ref": b["result_id"],
        "shorter": winner(a["length"], b["length"], higher_is_better=False),
        "safer": safer(),
        "length_delta": int(a["length"] - b["length"]),
        "min_clearance_delta": round(a["min_clearance"] - b["min_clearance"], 4),
        "weighted_cost_delta": round(a["weighted_cost"] - b["weighted_cost"], 4),
    })


def get_result(result_id: str, store: ResultStore = STORE) -> dict:
    found = store.get(result_id)
    if found is None:
        return _error("RESULT_NOT_FOUND", f"No result {result_id!r}.")
    return found
