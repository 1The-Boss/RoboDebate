"""Extra planners: Floyd-Warshall, PRM and RRT (owned by A).

All three return the same dict shape as backend.planners.astar / dijkstra_penalised:
    {found, path, length, cost, nodes_expanded}  (+ "trace": cells in the order the search visited them)
and every returned path is a valid 4-connected grid path (consecutive cells are adjacent), so
backend.verifier accepts it. The sampling planners (PRM, RRT) take a `seed`, so the same
(grid, seed) always gives the same path.

Honest note on what each one is good for on a static 20x20 grid:
  * Floyd-Warshall finds the same minimum-cost paths as Dijkstra (cost 1 + lam/(clearance+eps) per
    entered cell) but computes ALL pairs in O(N^3); its value is the reusable all-pairs table.
  * PRM and RRT are sampling-based: not optimal, usually longer, but they need no explicit
    search over every cell and scale to large or high-dimensional spaces.
"""
from __future__ import annotations

import heapq
from typing import Optional

import numpy as np

from backend.planners import _neighbors, clearance_map
from shared.constants import CLEARANCE_EPS, GRID_FREE

Cell = tuple[int, int]


def _not_found(expanded: int = 0) -> dict:
    return {"found": False, "path": [], "length": 0, "cost": 0.0, "nodes_expanded": expanded, "trace": []}


def _result(path: list[Cell], expanded: int, trace: list[Cell], cost: Optional[float] = None) -> dict:
    return {"found": True, "path": path, "length": len(path) - 1,
            "cost": float(len(path) - 1 if cost is None else cost), "nodes_expanded": expanded, "trace": trace}


# ---------------------------------------------------------------- geometry helpers
def raster_free(grid: np.ndarray, a: Cell, b: Cell) -> Optional[list[Cell]]:
    """Cells of the straight segment a->b as a 4-connected path, or None if it hits an obstacle."""
    rows, cols = grid.shape
    (r0, c0), (r1, c1) = a, b
    dr, dc = r1 - r0, c1 - c0
    n = max(abs(dr), abs(dc))
    if grid[r0, c0] != GRID_FREE:
        return None
    cells = [(r0, c0)]
    prev = (r0, c0)
    for i in range(1, n + 1):
        cur = (r0 + (2 * dr * i + n) // (2 * n), c0 + (2 * dc * i + n) // (2 * n))
        if cur == prev:
            continue
        if not (0 <= cur[0] < rows and 0 <= cur[1] < cols) or grid[cur] != GRID_FREE:
            return None
        if cur[0] != prev[0] and cur[1] != prev[1]:  # diagonal step: go through a free corner cell
            for corner in ((prev[0], cur[1]), (cur[0], prev[1])):
                if grid[corner] == GRID_FREE:
                    cells.append(corner)
                    break
            else:
                return None
        cells.append(cur)
        prev = cur
    return cells


def _erase_loops(path: list[Cell]) -> list[Cell]:
    """Remove cycles: whenever a cell repeats, cut everything between its two visits."""
    out: list[Cell] = []
    where: dict[Cell, int] = {}
    for cell in path:
        if cell in where:
            k = where[cell]
            for dropped in out[k + 1:]:
                where.pop(dropped, None)
            del out[k + 1:]
        else:
            where[cell] = len(out)
            out.append(cell)
    return out


def _shortcut(grid: np.ndarray, path: list[Cell]) -> list[Cell]:
    """Greedy smoothing: from each waypoint jump to the farthest cell reachable by a free straight segment."""
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        for j in range(len(path) - 1, i, -1):
            seg = raster_free(grid, path[i], path[j])
            if seg is not None and len(seg) - 1 <= j - i:  # only accept if it does not lengthen the path
                out.extend(seg[1:])
                i = j
                break
        else:
            out.append(path[i + 1])
            i += 1
    return _erase_loops(out)


def _join(segments: list[list[Cell]]) -> list[Cell]:
    path: list[Cell] = list(segments[0])
    for seg in segments[1:]:
        path.extend(seg[1:])
    return path


# ---------------------------------------------------------------- Floyd-Warshall
def floyd_warshall(grid, start: Cell, goal: Cell, lam: float = 0.0, clearance: Optional[np.ndarray] = None) -> dict:
    """All-pairs shortest paths on the clearance-penalised graph, then read off start->goal.

    Entering cell v costs 1 + lam/(clearance[v] + eps) (lam = 0 -> plain shortest path), the same cost
    as plan_dijkstra, so the optimal cost is identical; only the algorithm (O(N^3), all pairs) differs.
    """
    if lam < 0:
        raise ValueError("lam must be >= 0")
    grid = np.asarray(grid, dtype=int)
    start, goal = tuple(start), tuple(goal)
    clear = clearance_map(grid) if clearance is None else clearance
    free = [tuple(x) for x in np.argwhere(grid == GRID_FREE)]
    idx = {cell: i for i, cell in enumerate(free)}
    if start not in idx or goal not in idx:
        return _not_found()
    n = len(free)
    dist = np.full((n, n), np.inf)
    nxt = np.full((n, n), -1, dtype=np.int32)
    np.fill_diagonal(dist, 0.0)
    for u, cell in enumerate(free):
        for nb in _neighbors(grid, cell):
            v = idx[nb]
            dist[u, v] = 1.0 + lam / (float(clear[nb]) + CLEARANCE_EPS)
            nxt[u, v] = v
    for k in range(n):
        cand = dist[:, k:k + 1] + dist[k:k + 1, :]
        better = cand < dist - 1e-12
        dist = np.where(better, cand, dist)
        nxt = np.where(better, nxt[:, k:k + 1], nxt)
    s, g = idx[start], idx[goal]
    if nxt[s, g] < 0 and s != g:
        return _not_found(n)
    path, u = [start], s
    while u != g:
        u = int(nxt[u, g])
        path.append(free[u])
    order = sorted(free, key=lambda c: dist[s, idx[c]])  # cells by cost-to-reach, for the animation
    return _result(path, n, [c for c in order if np.isfinite(dist[s, idx[c]])], cost=float(dist[s, g]))


# ---------------------------------------------------------------- PRM
def prm(grid, start: Cell, goal: Cell, n_samples: int = 120, k: int = 8, seed: int = 0, max_rounds: int = 4) -> dict:
    """Probabilistic roadmap: sample free cells, join near neighbours by free straight segments,
    then run Dijkstra on the roadmap. Resamples with more nodes (up to max_rounds) if start and goal
    are not connected. Not optimal; the path is the shortest ON THE ROADMAP, then loop-erased."""
    grid = np.asarray(grid, dtype=int)
    start, goal = tuple(start), tuple(goal)
    rng = np.random.default_rng(seed)
    free = np.argwhere(grid == GRID_FREE)
    expanded = 0
    for rnd in range(max_rounds):
        m = min(len(free), n_samples * (rnd + 1))
        picks = rng.choice(len(free), size=m, replace=False)
        cells = [start, goal] + [tuple(int(x) for x in free[i]) for i in picks if tuple(free[i]) not in (start, goal)]
        pts = np.array(cells)
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        adj: dict[int, list[tuple[int, float]]] = {i: [] for i in range(len(cells))}
        seg: dict[tuple[int, int], list[Cell]] = {}
        for i in range(len(cells)):
            for j in np.argsort(d2[i])[1:k + 1]:
                j = int(j)
                if (i, j) in seg:
                    continue
                s = raster_free(grid, cells[i], cells[j])
                if s is None:
                    continue
                seg[(i, j)], seg[(j, i)] = s, s[::-1]
                w = float(len(s) - 1)
                adj[i].append((j, w))
                adj[j].append((i, w))
        best, parent, heap, trace = {0: 0.0}, {0: -1}, [(0.0, 0)], []
        while heap:
            g, u = heapq.heappop(heap)
            if g > best[u]:
                continue
            expanded += 1
            trace.append(cells[u])
            if u == 1:  # goal node
                chain, v = [], 1
                while v != -1:
                    chain.append(v)
                    v = parent[v]
                chain.reverse()
                path = _erase_loops(_join([seg[(a, b)] for a, b in zip(chain, chain[1:])]))
                return _result(path, expanded, trace)
            for v, w in adj[u]:
                if g + w < best.get(v, float("inf")):
                    best[v], parent[v] = g + w, u
                    heapq.heappush(heap, (g + w, v))
    return _not_found(expanded)


# ---------------------------------------------------------------- RRT
def rrt(grid, start: Cell, goal: Cell, max_iter: int = 3000, step: int = 6, goal_bias: float = 0.15,
        seed: int = 0, smooth: bool = True) -> dict:
    """Rapidly-exploring random tree: grow a tree from start by steering toward random samples
    (with `goal_bias` probability toward the goal) in steps of at most `step` cells, until the goal can be
    joined by a free segment. The raw tree path is loop-erased and, if `smooth`, greedily shortcut."""
    grid = np.asarray(grid, dtype=int)
    start, goal = tuple(start), tuple(goal)
    rng = np.random.default_rng(seed)
    free = np.argwhere(grid == GRID_FREE)
    nodes: list[Cell] = [start]
    parent: list[int] = [-1]
    edge: list[list[Cell]] = [[start]]
    seen = {start}
    for _ in range(max_iter):
        target = goal if rng.random() < goal_bias else tuple(int(x) for x in free[rng.integers(len(free))])
        near_i = int(((np.array(nodes) - np.array(target)) ** 2).sum(1).argmin())
        near = nodes[near_i]
        dr, dc = target[0] - near[0], target[1] - near[1]
        m = max(abs(dr), abs(dc))
        if m == 0:
            continue
        new = target if m <= step else (near[0] + (2 * dr * step + m) // (2 * m), near[1] + (2 * dc * step + m) // (2 * m))
        if new in seen:
            continue
        seg = raster_free(grid, near, new)
        if seg is None:
            continue
        nodes.append(new)
        parent.append(near_i)
        edge.append(seg)
        seen.add(new)
        if max(abs(new[0] - goal[0]), abs(new[1] - goal[1])) <= step:
            tail = raster_free(grid, new, goal)
            if tail is not None:
                nodes.append(goal)
                parent.append(len(nodes) - 2)
                edge.append(tail)
                chain, v = [], len(nodes) - 1
                while v != -1:
                    chain.append(v)
                    v = parent[v]
                chain.reverse()
                path = _erase_loops(_join([edge[v] for v in chain]))
                if smooth:
                    path = _shortcut(grid, path)
                return _result(path, len(nodes), list(nodes))
    return _not_found(len(nodes))
