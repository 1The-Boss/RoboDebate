"""STUB MCP server for Person B (generated; do not hand-edit the canned data).

Same tool names and return shapes as backend/mcp_server.py (see contracts.md), but every
answer is canned, so the agent layer can be built before the real backend is wired in.
It is self-contained: it imports nothing from backend/.

Canned world: ONE scenario (s21-20x20-d5). Whatever seed/size you ask get_scenario for, you get
this scenario back. It is chosen because the trade-off is real: the efficient path has
38 moves but 19 cells below the safety margin, the safe path has
40 moves and only 4.

  plan_astar(...)                  -> the efficient path (any heuristic_weight)
  plan_dijkstra(lam=0, ...)        -> the efficient path
  plan_dijkstra(lam>0, ...)        -> the safe path (within_budget is computed from length_budget)
  verify_path(path)                -> canned metrics, but ONLY for those two paths; any other path
                                      returns INVALID_ARGUMENT (the stub does not verify arbitrary paths)
  compare_paths(a, b)              -> canned comparison, only for the two canned paths
  get_result(result_id)            -> any result this stub produced

Run: python -m backend.stub_server
"""
from __future__ import annotations

import threading

SCENARIO_META = {'scenario_id': 's21-20x20-d5',
 'seed': 21,
 'rows': 20,
 'cols': 20,
 'density': 0.05,
 'start': [0, 0],
 'goal': [19, 19]}

# '#' = obstacle, '.' = free
GRID_ROWS = ['.......#.....#......', '...#...#.....#......', '.......#.#...#...##.', '....#..#...........#',
 '.......#.#.......#..', '.......#.......#....', '...................#', '....#..#..#.........',
 '.......###...#......', '..#....#.....#......', '.......#.....#......', '....#..#..#..#...#..',
 '....................', '.............#......', '.............#......', '..##.#.......#......',
 '.............#......', '.......#.....#......', '.......#.....#......', '.......#.....#......']

CANNED = {'efficient': {'tool': 'plan_astar',
               'scenario_id': 's21-20x20-d5',
               'params': {'heuristic_weight': 1.0},
               'found': True,
               'path': [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0], [7, 0], [8, 0],
                        [9, 0], [10, 0], [11, 0], [12, 0], [12, 1], [12, 2], [12, 3], [12, 4],
                        [12, 5], [12, 6], [12, 7], [12, 8], [12, 9], [12, 10], [12, 11], [12, 12],
                        [12, 13], [12, 14], [13, 14], [14, 14], [15, 14], [16, 14], [17, 14],
                        [18, 14], [19, 14], [19, 15], [19, 16], [19, 17], [19, 18], [19, 19]],
               'length': 38,
               'cost': 38.0,
               'nodes_expanded': 124,
               'within_budget': None},
 'safe': {'tool': 'plan_dijkstra',
          'scenario_id': 's21-20x20-d5',
          'params': {'lam': 16.0, 'length_budget': None},
          'found': True,
          'path': [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0], [7, 0], [8, 0], [9, 0],
                   [10, 0], [11, 0], [12, 0], [12, 1], [13, 1], [13, 2], [13, 3], [13, 4], [13, 5],
                   [13, 6], [13, 7], [13, 8], [13, 9], [13, 10], [13, 11], [12, 11], [12, 12],
                   [12, 13], [12, 14], [12, 15], [13, 15], [13, 16], [14, 16], [15, 16], [15, 17],
                   [15, 18], [16, 18], [16, 19], [17, 19], [18, 19], [19, 19]],
          'length': 40,
          'cost': 250.59,
          'nodes_expanded': 349,
          'within_budget': None},
 'verify_efficient': {'scenario_id': 's21-20x20-d5',
                      'valid': True,
                      'collisions': [],
                      'violations': [],
                      'first_violation_cell': None,
                      'length': 38,
                      'optimal_length': 38,
                      'length_ratio_vs_optimal': 1.0,
                      'weighted_cost': 105.334,
                      'min_clearance': 1.0,
                      'mean_clearance': 2.1464,
                      'meets_margin': False,
                      'cells_below_margin': 19,
                      'first_low_clearance_cell': [12, 3]},
 'verify_safe': {'scenario_id': 's21-20x20-d5',
                 'valid': True,
                 'collisions': [],
                 'violations': [],
                 'first_violation_cell': None,
                 'length': 40,
                 'optimal_length': 38,
                 'length_ratio_vs_optimal': 1.0526,
                 'weighted_cost': 92.6475,
                 'min_clearance': 1.0,
                 'mean_clearance': 2.8726,
                 'meets_margin': False,
                 'cells_below_margin': 4,
                 'first_low_clearance_cell': [12, 11]},
 'compare': {'scenario_id': 's21-20x20-d5',
             'shorter': 'a',
             'safer': 'b',
             'length_delta': -2,
             'min_clearance_delta': 0.0,
             'weighted_cost_delta': 12.6865}}

_lock = threading.Lock()
_results: dict = {}
_counter = 0


def _scenario() -> dict:
    grid = [[1 if ch == "#" else 0 for ch in row] for row in GRID_ROWS]
    return {**SCENARIO_META, "grid": grid}


def _put(kind: str, payload: dict) -> dict:
    global _counter
    with _lock:
        _counter += 1
        stored = {"result_id": f"res_{kind}_{_counter:04d}", **payload}
        _results[stored["result_id"]] = stored
    return stored


def _error(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


def _check_scenario(scenario_id: str):
    if scenario_id != SCENARIO_META["scenario_id"]:
        return _error("SCENARIO_NOT_FOUND", f"Stub only knows {SCENARIO_META['scenario_id']!r}. Call get_scenario first.")
    return None


def _same(path_a, path_b) -> bool:
    return [list(c) for c in path_a] == [list(c) for c in path_b]


def get_scenario(seed: int = 0, rows: int = 20, cols: int = 20, density: float = 0.05) -> dict:
    """STUB: always returns the one canned scenario, whatever the arguments."""
    return _scenario()


def plan_astar(scenario_id: str, heuristic_weight: float = 1.0) -> dict:
    """STUB: returns the canned efficient path for any heuristic_weight >= 1.0."""
    if (err := _check_scenario(scenario_id)):
        return err
    if heuristic_weight < 1.0:
        return _error("INVALID_ARGUMENT", "heuristic_weight must be >= 1.0")
    return _put("astar", {**CANNED["efficient"], "params": {"heuristic_weight": float(heuristic_weight)}})


def plan_dijkstra(scenario_id: str, lam: float, length_budget: int | None = None) -> dict:
    """STUB: lam == 0 gives the efficient path, lam > 0 gives the safe path."""
    if (err := _check_scenario(scenario_id)):
        return err
    if lam < 0:
        return _error("INVALID_ARGUMENT", "lam must be >= 0")
    base = CANNED["efficient"] if lam == 0 else CANNED["safe"]
    within = None if length_budget is None else base["length"] <= length_budget
    return _put("dijkstra", {
        **base,
        "params": {"lam": float(lam), "length_budget": None if length_budget is None else float(length_budget)},
        "within_budget": within,
    })


def verify_path(scenario_id: str, path: list[list[int]]) -> dict:
    """STUB: canned metrics for the two canned paths only."""
    if (err := _check_scenario(scenario_id)):
        return err
    if _same(path, CANNED["efficient"]["path"]):
        return _put("verify", CANNED["verify_efficient"])
    if _same(path, CANNED["safe"]["path"]):
        return _put("verify", CANNED["verify_safe"])
    return _error("INVALID_ARGUMENT", "Stub can only verify the two canned paths (use plan_astar / plan_dijkstra output).")


def compare_paths(scenario_id: str, path_a: list[list[int]], path_b: list[list[int]]) -> dict:
    """STUB: canned comparison; a = efficient path, b = safe path (other pairs are rejected)."""
    if (err := _check_scenario(scenario_id)):
        return err
    if not (_same(path_a, CANNED["efficient"]["path"]) and _same(path_b, CANNED["safe"]["path"])):
        return _error("INVALID_ARGUMENT", "Stub only compares (efficient path, safe path) in that order.")
    a = verify_path(scenario_id, path_a)
    b = verify_path(scenario_id, path_b)
    return _put("compare", {
        "scenario_id": scenario_id, "a_verify_ref": a["result_id"], "b_verify_ref": b["result_id"], **CANNED["compare"],
    })


def get_result(result_id: str) -> dict:
    """STUB: fetch any result this stub produced."""
    found = _results.get(result_id)
    return found if found is not None else _error("RESULT_NOT_FOUND", f"No result {result_id!r}.")


TOOL_FUNCTIONS = [get_scenario, plan_astar, plan_dijkstra, verify_path, compare_paths, get_result]


def build_server():
    try:
        from fastmcp import FastMCP
    except ImportError:  # official SDK fallback: pip install mcp
        from mcp.server.fastmcp import FastMCP
    server = FastMCP("robodebate-stub")
    for fn in TOOL_FUNCTIONS:
        server.tool()(fn)
    return server


if __name__ == "__main__":
    build_server().run()