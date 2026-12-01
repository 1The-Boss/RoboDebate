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
from shared.constants import CLEARANCE_EPS, GRID_FREE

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


def astar(grid, start: Cell, goal: Cell, heuristic_weight: float = 1.0) -> dict:
    """Weighted A* with a Manhattan heuristic. weight 1.0 is optimal; larger is greedier.

    Returns {found, path, length, cost, nodes_expanded}. cost == length (unit moves).
    `nodes_expanded` counts non-stale pops from the open list.
    """
    grid = np.asarray(grid, dtype=int)
    start, goal = tuple(start), tuple(goal)
    if heuristic_weight < 1.0:
        raise ValueError("heuristic_weight must be >= 1.0")
    if grid[start] != GRID_FREE or grid[goal] != GRID_FREE:
        return _not_found(0)

    def h(cell: Cell) -> float:
        return heuristic_weight * (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]))

    best_g: dict[Cell, int] = {start: 0}
    parent: dict[Cell, Optional[Cell]] = {start: None}
    counter = 0
    heap = [(h(start), h(start), counter, 0, start)]  # (f, h, tiebreak, g, cell)
    expanded = 0

    while heap:
        _, _, _, g, cell = heapq.heappop(heap)
        if g > best_g[cell]:
            continue  # stale entry, a better route to this cell was found later
        expanded += 1
        if cell == goal:
            path = _reconstruct(parent, goal)
            return {
                "found": True,
                "path": path,
                "length": len(path) - 1,
                "cost": float(len(path) - 1),
                "nodes_expanded": expanded,
            }
        for nb in _neighbors(grid, cell):
            ng = g + 1
            if ng < best_g.get(nb, float("inf")):
                best_g[nb] = ng
                parent[nb] = cell
                counter += 1
                heapq.heappush(heap, (ng + h(nb), h(nb), counter, ng, nb))
    return _not_found(expanded)


def dijkstra_penalised(
    grid,
    start: Cell,
    goal: Cell,
    lam: float,
    length_budget: Optional[int] = None,
    clearance: Optional[np.ndarray] = None,
) -> dict:
    """Dijkstra on the clearance-penalised cost map.

    Entering cell c costs 1 + lam / (clearance(c) + CLEARANCE_EPS). lam = 0 is plain
    shortest path. `length_budget` is NOT enforced by the search; the result reports
    `within_budget` so the caller can lower lam and retry.

    Returns {found, path, length, cost, nodes_expanded, within_budget}.
    """
    grid = np.asarray(grid, dtype=int)
    start, goal = tuple(start), tuple(goal)
    if lam < 0:
        raise ValueError("lam must be >= 0")
    if grid[start] != GRID_FREE or grid[goal] != GRID_FREE:
        return _not_found(0, within_budget=None if length_budget is None else False)
    clear = clearance_map(grid) if clearance is None else clearance

    best: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Optional[Cell]] = {start: None}
    counter = 0
    heap = [(0.0, counter, start)]
    expanded = 0

    while heap:
        cost, _, cell = heapq.heappop(heap)
        if cost > best[cell]:
            continue
        expanded += 1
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
        for nb in _neighbors(grid, cell):
            ncost = cost + 1.0 + lam / (float(clear[nb]) + CLEARANCE_EPS)
            if ncost < best.get(nb, float("inf")):
                best[nb] = ncost
                parent[nb] = cell
                counter += 1
                heapq.heappush(heap, (ncost, counter, nb))
    return _not_found(expanded, within_budget=None if length_budget is None else False)


def shortest_length(grid, start: Cell, goal: Cell) -> Optional[int]:
    """Optimal number of moves (unit-cost A*), or None if unreachable."""
    res = astar(grid, start, goal, 1.0)
    return res["length"] if res["found"] else None