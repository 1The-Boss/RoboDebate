"""Tool logic behind the MCP server (owned by A).

Plain functions returning JSON-serializable dicts, so they can be tested without MCP.
Any tool may return {"error": {"code": ..., "message": ...}} instead of a result
(see contracts.md section 4).
"""
from __future__ import annotations

from typing import Optional

from backend.planners import astar, dijkstra_penalised
from backend.planners_extra import floyd_warshall, prm, rrt
from backend.scenario import generate_scenario
from backend.store import STORE, ResultStore
from backend.verifier import normalize_path, verify_path as _verify
import math
from shared.constants import DEFAULT_COLS, DEFAULT_DENSITY, DEFAULT_ROWS, LENGTH_BUDGET_RATIO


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
    # enforce_budget only when the caller passed a budget, so lam still shapes the path otherwise
    # (otherwise every Dijkstra call would return the same budget-optimal path and the agents would converge).
    # Search budget: the caller's, or (if omitted) the standard budget, so the planner always
    # looks for the safest path that would still pass verification. Reported params/within_budget
    # keep reflecting only what the caller passed.
    search_budget = int(length_budget) if length_budget is not None else math.ceil(rec.optimal_length * LENGTH_BUDGET_RATIO)
    try:
        res = dijkstra_penalised(
            rec.grid, rec.scenario["start"], rec.scenario["goal"], float(lam),
            search_budget, rec.clearance, enforce_budget=length_budget is not None,
        )
        if length_budget is None:
            res["within_budget"] = None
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


def _planner_result(store: ResultStore, kind: str, tool: str, scenario_id: str, params: dict, res: dict,
                    length_budget: Optional[int]) -> dict:
    return store.put(kind, {
        "tool": tool,
        "scenario_id": scenario_id,
        "params": params,
        "found": res["found"],
        "path": _cells(res["path"]),
        "length": int(res["length"]),
        "cost": round(float(res["cost"]), 4),
        "nodes_expanded": int(res["nodes_expanded"]),
        "within_budget": None if length_budget is None or not res["found"] else int(res["length"]) <= int(length_budget),
    })


def _resolved_seed(rec, seed: Optional[int]) -> int:
    """Sampling planners are reproducible: the default seed is the scenario's own seed."""
    return int(rec.scenario.get("seed", 0)) if seed is None else int(seed)


def plan_floyd_warshall(scenario_id: str, lam: float = 0.0, length_budget: Optional[int] = None,
                        store: ResultStore = STORE) -> dict:
    rec, err = _record_or_error(scenario_id, store)
    if err:
        return err
    try:
        res = floyd_warshall(rec.grid, rec.scenario["start"], rec.scenario["goal"], float(lam), rec.clearance)
    except ValueError as exc:
        return _error("INVALID_ARGUMENT", str(exc))
    params = {"lam": float(lam), "length_budget": None if length_budget is None else float(length_budget)}
    return _planner_result(store, "fw", "plan_floyd_warshall", scenario_id, params, res, length_budget)


def plan_prm(scenario_id: str, n_samples: int = 120, seed: Optional[int] = None, length_budget: Optional[int] = None,
             store: ResultStore = STORE) -> dict:
    rec, err = _record_or_error(scenario_id, store)
    if err:
        return err
    if not 20 <= int(n_samples) <= 1000:
        return _error("INVALID_ARGUMENT", "n_samples must be between 20 and 1000")
    used = _resolved_seed(rec, seed)
    res = prm(rec.grid, rec.scenario["start"], rec.scenario["goal"], n_samples=int(n_samples), seed=used)
    params = {"n_samples": float(n_samples), "seed": float(used),
              "length_budget": None if length_budget is None else float(length_budget)}
    return _planner_result(store, "prm", "plan_prm", scenario_id, params, res, length_budget)


def plan_rrt(scenario_id: str, max_iter: int = 3000, seed: Optional[int] = None, length_budget: Optional[int] = None,
             store: ResultStore = STORE) -> dict:
    rec, err = _record_or_error(scenario_id, store)
    if err:
        return err
    if not 100 <= int(max_iter) <= 20000:
        return _error("INVALID_ARGUMENT", "max_iter must be between 100 and 20000")
    used = _resolved_seed(rec, seed)
    res = rrt(rec.grid, rec.scenario["start"], rec.scenario["goal"], max_iter=int(max_iter), seed=used)
    params = {"max_iter": float(max_iter), "seed": float(used),
              "length_budget": None if length_budget is None else float(length_budget)}
    return _planner_result(store, "rrt", "plan_rrt", scenario_id, params, res, length_budget)


def recommend_planner(scenario_id: str, length_budget: Optional[int] = None, store: ResultStore = STORE) -> dict:
    """Ask the trained selector which planner (and parameters) it expects to score best on this map.

    Advice, not evidence: it returns NO path. Call the recommended tool to get a path, then verify it.
    Declines (in_distribution=false, falls back to plan_dijkstra with a budget) for maps unlike the
    training data (20x20, 5% obstacles), because the model is measurably worse there.
    """
    from backend import learned
    from backend.scenario import parse_scenario_id

    rec, err = _record_or_error(scenario_id, store)
    if err:
        return err
    budget = int(length_budget) if length_budget is not None else math.ceil(rec.optimal_length * LENGTH_BUDGET_RATIO)
    try:
        _, rows, cols, density = parse_scenario_id(scenario_id)
    except ValueError:
        rows, cols, density = rec.grid.shape[0], rec.grid.shape[1], None
    in_dist = (rows, cols) == (20, 20) and density is not None and abs(density - 0.05) < 1e-9
    if not in_dist:
        arm = "dijkstra_budget"
        idx = learned.ARM_NAMES.index(arm)
        return store.put("recommend", {
            "tool": "recommend_planner", "scenario_id": scenario_id, "in_distribution": False,
            "recommended_tool": learned.ARMS[idx][1], "recommended_params": learned.arm_params(idx, budget, 0),
            "arm": arm, "predicted_utility": {},
            "note": "Map is outside the model's training distribution (20x20, 5% obstacles); using the exact budget-constrained planner instead of a prediction.",
        })
    try:
        out = learned.recommend(rec.scenario, rec.grid, rec.clearance, rec.optimal_length, budget)
    except (FileNotFoundError, OSError, ValueError) as exc:
        return _error("INTERNAL", f"planner model unavailable ({exc}); run python -m scripts.train_planner_model")
    return store.put("recommend", {
        "tool": "recommend_planner", "scenario_id": scenario_id, "in_distribution": True,
        "recommended_tool": out["tool"], "recommended_params": out["params"], "arm": out["arm"],
        "predicted_utility": out["predicted_utility"],
        "note": "Prediction from a model trained on generated maps; verify the resulting path before relying on it.",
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
