"""A* and clearance-penalised Dijkstra (owned by A). Pure functions, no I/O.

Conventions (see contracts.md section 1): 4-connected moves, cells are (row, col)
tuples internally, A* cost = number of moves, Dijkstra cost of entering cell c is
1 + lam / (clearance(c) + CLEARANCE_EPS).
"""
from __future__ import annotations

import heapq
from typing import Optional

import numpy as np
from scipy.ndimage import distance_transform_edt

from backend.scenario import MOVES
from shared.constants import CLEARANCE_EPS, GRID_FREE, SAFETY_MARGIN

Cell = tuple[int, int]


def clearance_map(grid) -> np.ndarray:
    """Euclidean distance (in cells) from each cell to the nearest obstacle cell.

    Obstacle cells are 0. The grid border is NOT an obstacle. With no obstacles
    at all, every cell gets max(rows, cols).
    """
    grid = np.asarray(grid, dtype=int)
    free = grid == GRID_FREE
    if free.all():
        return np.full(grid.shape, float(max(grid.shape)))
    return distance_transform_edt(free)


def _neighbors(grid: np.ndarray, cell: Cell):
    rows, cols = grid.shape
    r, c = cell
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == GRID_FREE:
            yield (nr, nc)


def _reconstruct(parent: dict, goal: Cell) -> list[Cell]:
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def _not_found(nodes_expanded: int, **extra) -> dict:
    out = {"found": False, "path": [], "length": 0, "cost": 0.0, "nodes_expanded": nodes_expanded}
    out.update(extra)
    return out


def astar(
    grid,
    start: Cell,
    goal: Cell,
    heuristic_weight: float = 1.0,
    clearance: Optional[np.ndarray] = None,
    trace: Optional[list[Cell]] = None,
) -> dict:
    """Weighted A* with a Manhattan heuristic. weight 1.0 is optimal; larger is greedier.

    Returns {found, path, length, cost, nodes_expanded}. cost == length (unit moves).
    `nodes_expanded` counts non-stale pops from the open list.

    If `clearance` is given and heuristic_weight == 1.0, ties between equally short paths are
    broken in favour of the one with the least clearance penalty (lexicographic cost
    (moves, penalty)). Length and optimality are unchanged; only WHICH shortest path is returned.
    """
    grid = np.asarray(grid, dtype=int)
    start, goal = tuple(start), tuple(goal)
    if heuristic_weight < 1.0:
        raise ValueError("heuristic_weight must be >= 1.0")
    if grid[start] != GRID_FREE or grid[goal] != GRID_FREE:
        return _not_found(0)
    if clearance is not None and heuristic_weight == 1.0:
        return _astar_safest_shortest(grid, start, goal, clearance, trace)

    rows, cols = grid.shape
    g_list = grid.tolist()
    gr, gc = goal
    h0 = heuristic_weight * (abs(start[0] - gr) + abs(start[1] - gc))

    best_g: dict[Cell, int] = {start: 0}
    parent: dict[Cell, Optional[Cell]] = {start: None}
    counter = 0
    heap = [(h0, h0, counter, 0, start)]  # (f, h, tiebreak, g, cell)
    expanded = 0

    while heap:
        _, _, _, g, cell = heapq.heappop(heap)
        if g > best_g[cell]:
            continue  # stale entry, a better route to this cell was found later
        expanded += 1
        if trace is not None:
            trace.append(cell)
        if cell == goal:
            path = _reconstruct(parent, goal)
            return {
                "found": True,
                "path": path,
                "length": len(path) - 1,
                "cost": float(len(path) - 1),
                "nodes_expanded": expanded,
            }
        r, c = cell
        ng = g + 1
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and g_list[nr][nc] == GRID_FREE:
                nb = (nr, nc)
                if ng < best_g.get(nb, float("inf")):
                    best_g[nb] = ng
                    parent[nb] = cell
                    counter += 1
                    hn = heuristic_weight * (abs(nr - gr) + abs(nc - gc))
                    heapq.heappush(heap, (ng + hn, hn, counter, ng, nb))
    return _not_found(expanded)


def _astar_safest_shortest(
    grid: np.ndarray,
    start: Cell,
    goal: Cell,
    clearance: np.ndarray,
    trace: Optional[list[Cell]] = None,
) -> dict:
    """A* with lexicographic cost (moves, clearance penalty): shortest, then safest shortest."""
    rows, cols = grid.shape
    g_list = grid.tolist()
    c_list = clearance.tolist()
    gr, gc = goal
    # Admissible and consistent per-step penalty lower bound (1e-12 guard avoids 1-ULP float inversion).
    min_pen = (1.0 / (float(clearance.max()) + CLEARANCE_EPS)) * (1.0 - 1e-12)
    h0 = abs(start[0] - gr) + abs(start[1] - gc)

    best: dict[Cell, tuple[int, float]] = {start: (0, 0.0)}
    parent: dict[Cell, Optional[Cell]] = {start: None}
    counter = 0
    heap = [(h0, h0 * min_pen, h0, counter, (0, 0.0), start)]
    expanded = 0
    while heap:
        _, _, _, _, g, cell = heapq.heappop(heap)
        if g > best[cell]:
            continue
        expanded += 1
        if trace is not None:
            trace.append(cell)
        if cell == goal:
            path = _reconstruct(parent, goal)
            return {"found": True, "path": path, "length": len(path) - 1,
                    "cost": float(len(path) - 1), "nodes_expanded": expanded}
        r, c = cell
        g0, g1 = g[0] + 1, g[1]
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and g_list[nr][nc] == GRID_FREE:
                nb = (nr, nc)
                ng = (g0, g1 + 1.0 / (c_list[nr][nc] + CLEARANCE_EPS))
                if ng < best.get(nb, (float("inf"), float("inf"))):
                    best[nb] = ng
                    parent[nb] = cell
                    counter += 1
                    hn = abs(nr - gr) + abs(nc - gc)
                    heapq.heappush(heap, (g0 + hn, ng[1] + hn * min_pen, hn, counter, ng, nb))
    return _not_found(expanded)


def dijkstra_penalised(
    grid,
    start: Cell,
    goal: Cell,
    lam: float,
    length_budget: Optional[int] = None,
    clearance: Optional[np.ndarray] = None,
    enforce_budget: bool = False,
    trace: Optional[list[Cell]] = None,
) -> dict:
    """Dijkstra on the clearance-penalised cost map.

    Entering cell c costs 1 + lam / (clearance(c) + CLEARANCE_EPS). lam = 0 is plain
    shortest path. `length_budget` is NOT enforced unless `enforce_budget` is true; otherwise
    the result reports `within_budget` so the caller can lower lam and retry.

    With `enforce_budget=True`, a `length_budget` and lam > 0, the search returns the path of at
    most `length_budget` moves with the fewest cells below SAFETY_MARGIN, ties broken by the
    penalised cost. If no path fits the budget it falls back to the plain search.

    Returns {found, path, length, cost, nodes_expanded, within_budget}.
    """
    grid = np.asarray(grid, dtype=int)
    start, goal = tuple(start), tuple(goal)
    if lam < 0:
        raise ValueError("lam must be >= 0")
    if grid[start] != GRID_FREE or grid[goal] != GRID_FREE:
        return _not_found(0, within_budget=None if length_budget is None else False)
    clear = clearance_map(grid) if clearance is None else clearance

    if enforce_budget and length_budget is not None and lam > 0:
        budget = min(int(length_budget), max(0, grid.size - 1))
        res = _safest_within_budget(grid, start, goal, lam, budget, clear, trace)
        if res is not None:
            return res
        if trace is not None:
            trace.clear()

    rows, cols = grid.shape
    g_list = grid.tolist()
    c_list = clear.tolist()
    gr, gc = goal
    min_step = (1.0 + lam / (float(clear.max()) + CLEARANCE_EPS)) * (1.0 - 1e-12)
    h0 = abs(start[0] - gr) + abs(start[1] - gc)

    best: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Optional[Cell]] = {start: None}
    counter = 0
    heap = [(h0 * min_step, counter, 0.0, start)]
    expanded = 0

    while heap:
        _, _, cost, cell = heapq.heappop(heap)
        if cost > best[cell]:
            continue
        expanded += 1
        if trace is not None:
            trace.append(cell)
        if cell == goal:
            path = _reconstruct(parent, goal)
            length = len(path) - 1
            return {
                "found": True,
                "path": path,
                "length": length,
                "cost": float(cost),
                "nodes_expanded": expanded,
                "within_budget": None if length_budget is None else length <= length_budget,
            }
        r, c = cell
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and g_list[nr][nc] == GRID_FREE:
                nb = (nr, nc)
                ncost = cost + 1.0 + lam / (c_list[nr][nc] + CLEARANCE_EPS)
                if ncost < best.get(nb, float("inf")):
                    best[nb] = ncost
                    parent[nb] = cell
                    counter += 1
                    hn = abs(nr - gr) + abs(nc - gc)
                    heapq.heappush(heap, (ncost + hn * min_step, counter, ncost, nb))
    return _not_found(expanded, within_budget=None if length_budget is None else False)


def _safest_within_budget(
    grid, start: Cell, goal: Cell, lam: float, budget: int, clear, trace: Optional[list[Cell]] = None
) -> Optional[dict]:
    """Minimise (cells below margin, penalised cost) over paths of <= budget moves via A*."""
    rows, cols = grid.shape
    g_list = grid.tolist()
    c_list = clear.tolist()
    gr, gc = goal
    h0 = abs(start[0] - gr) + abs(start[1] - gc)
    if h0 > budget:
        return None
    min_step = (1.0 + lam / (float(clear.max()) + CLEARANCE_EPS)) * (1.0 - 1e-12)

    popped: dict[Cell, list[tuple[int, int, float]]] = {}
    parents: list[tuple[Cell, int]] = []
    counter = 0
    heap = [(0, h0 * min_step, 0, counter, 0, 0.0, start, -1)]
    expanded = 0
    while heap:
        _, _, steps, _, u, p, cell, pid = heapq.heappop(heap)
        seen = popped.get(cell)
        if seen and any(s0 <= steps and (u0, p0) <= (u, p) for s0, u0, p0 in seen):
            continue
        if seen is None:
            popped[cell] = [(steps, u, p)]
        else:
            seen.append((steps, u, p))
        expanded += 1
        if trace is not None:
            trace.append(cell)
        idx = len(parents)
        parents.append((cell, pid))
        if cell == goal:
            path: list[Cell] = []
            cur = idx
            while cur != -1:
                c, cur = parents[cur]
                path.append(c)
            path.reverse()
            return {"found": True, "path": path, "length": len(path) - 1, "cost": float(p),
                    "nodes_expanded": expanded, "within_budget": True}
        r, c = cell
        nsteps = steps + 1
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and g_list[nr][nc] == GRID_FREE:
                hn = abs(nr - gr) + abs(nc - gc)
                if nsteps + hn > budget:
                    continue
                nb = (nr, nc)
                cl_nb = c_list[nr][nc]
                nu = u + (1 if nb != goal and cl_nb < SAFETY_MARGIN else 0)
                np_cost = p + 1.0 + lam / (cl_nb + CLEARANCE_EPS)
                nseen = popped.get(nb)
                if nseen and any(s0 <= nsteps and (u0, p0) <= (nu, np_cost) for s0, u0, p0 in nseen):
                    continue
                counter += 1
                heapq.heappush(heap, (nu, np_cost + hn * min_step, nsteps, counter, nu, np_cost, nb, idx))
    return None


def shortest_length(grid, start: Cell, goal: Cell) -> Optional[int]:
    """Optimal number of moves (unit-cost A*), or None if unreachable."""
    res = astar(grid, start, goal, 1.0)
    return res["length"] if res["found"] else None
