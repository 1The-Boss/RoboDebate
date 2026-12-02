"""STUB MCP server for Person B (generated; do not hand-edit the canned data).

Same tool names and return shapes as backend/mcp_server.py (see contracts.md), but every
answer is canned, so the agent layer can be built before the real backend is wired in.
It is self-contained: it imports nothing from backend/.

Canned world: ONE scenario (s21-20x20-d5). Whatever seed/size you ask get_scenario for, you get
this scenario back. It is chosen because the trade-off is real: the efficient path has
38 moves but 9 cells below the safety margin, the safe path has
40 moves and only 4.

  plan_astar(...)                  -> the efficient path (any heuristic_weight)
  plan_dijkstra(lam=0, ...)        -> the efficient path
  plan_dijkstra(lam>0, ...)        -> the safest canned path that fits the length budget
  verify_path(path)                -> canned metrics, but ONLY for those two paths; any other path
                                      returns INVALID_ARGUMENT (the stub does not verify arbitrary paths)
  compare_paths(a, b)              -> canned comparison, only for the two canned paths
  get_result(result_id)            -> any result this stub produced

Run: python -m backend.stub_server
"""
from __future__ import annotations

import heapq
import math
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
               'path': [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [5, 1], [5, 2], [5, 3],
                        [5, 4], [5, 5], [6, 5], [6, 6], [6, 7], [6, 8], [6, 9], [6, 10], [6, 11],
                        [6, 12], [6, 13], [6, 14], [7, 14], [7, 15], [7, 16], [8, 16], [8, 17],
                        [8, 18], [9, 18], [9, 19], [10, 19], [11, 19], [12, 19], [13, 19], [14, 19],
                        [15, 19], [16, 19], [17, 19], [18, 19], [19, 19]],
               'length': 38,
               'cost': 38.0,
               'nodes_expanded': 253,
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
          'nodes_expanded': 294,
          'within_budget': None},
 'verify_efficient': {'scenario_id': 's21-20x20-d5',
                      'valid': True,
                      'collisions': [],
                      'violations': [],
                      'first_violation_cell': None,
                      'length': 38,
                      'optimal_length': 38,
                      'length_ratio_vs_optimal': 1.0,
                      'weighted_cost': 92.3023,
                      'min_clearance': 1.0,
                      'mean_clearance': 2.6837,
                      'meets_margin': False,
                      'cells_below_margin': 9,
                      'first_low_clearance_cell': [6, 5]},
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
             'weighted_cost_delta': -0.3452}}

_OBSTACLES = [(r, c) for r, row in enumerate(GRID_ROWS) for c, value in enumerate(row) if value == "#"]
_CLEARANCE = [
    [0.0 if GRID_ROWS[r][c] == "#" else min(math.hypot(r - ro, c - co) for ro, co in _OBSTACLES)
     for c in range(len(GRID_ROWS[0]))]
    for r in range(len(GRID_ROWS))
]
_MAX_CLEAR = max(max(row) for row in _CLEARANCE)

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


def _path_cost(path, lam: float) -> float:
    return round(sum(1.0 + lam / (_CLEARANCE[r][c] + 0.5) for r, c in path[1:]), 4)


def _budgeted_expansions(lam: float, budget: int) -> int:
    rows, cols = len(GRID_ROWS), len(GRID_ROWS[0])
    start, goal = tuple(SCENARIO_META["start"]), tuple(SCENARIO_META["goal"])
    gr, gc = goal
    budget = min(max(budget, 0), rows * cols - 1)
    h0 = abs(start[0] - gr) + abs(start[1] - gc)
    if h0 > budget:
        return CANNED["safe"]["nodes_expanded"]
    min_step = (1.0 + lam / (_MAX_CLEAR + 0.5)) * (1.0 - 1e-12)
    popped: dict = {}
    counter = 0
    heap = [(0, h0 * min_step, 0, counter, 0, 0.0, start)]
    expanded = 0
    while heap:
        _, _, steps, _, u, p, cell = heapq.heappop(heap)
        seen = popped.get(cell)
        if seen and any(s0 <= steps and (u0, p0) <= (u, p) for s0, u0, p0 in seen):
            continue
        popped.setdefault(cell, []).append((steps, u, p))
        expanded += 1
        if cell == goal:
            return expanded
        r, c = cell
        nsteps = steps + 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and GRID_ROWS[nr][nc] == ".":
                hn = abs(nr - gr) + abs(nc - gc)
                if nsteps + hn > budget:
                    continue
                nb = (nr, nc)
                cl_nb = _CLEARANCE[nr][nc]
                nu = u + (1 if nb != goal and cl_nb < 2.0 else 0)
                np_cost = p + 1.0 + lam / (cl_nb + 0.5)
                nseen = popped.get(nb)
                if nseen and any(s0 <= nsteps and (u0, p0) <= (nu, np_cost) for s0, u0, p0 in nseen):
                    continue
                counter += 1
                heapq.heappush(heap, (nu, np_cost + hn * min_step, nsteps, counter, nu, np_cost, nb))
    return CANNED["safe"]["nodes_expanded"]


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
    """STUB: return a canned path based on clearance and the requested move budget."""
    if (err := _check_scenario(scenario_id)):
        return err
    if lam < 0:
        return _error("INVALID_ARGUMENT", "lam must be >= 0")
    budget = None if length_budget is None else int(length_budget)
    if lam == 0:
        base = CANNED["efficient"]
    elif budget is not None and 38 <= budget < 40:
        base = CANNED["efficient"]
    else:
        base = CANNED["safe"]
    within = None if budget is None else base["length"] <= budget
    nodes_expanded = CANNED["safe"]["nodes_expanded"]
    if lam > 0 and budget is not None and budget >= 38:
        nodes_expanded = _budgeted_expansions(float(lam), budget)
    return _put("dijkstra", {
        **base,
        "tool": "plan_dijkstra",
        "cost": _path_cost(base["path"], float(lam)),
        "nodes_expanded": nodes_expanded,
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
