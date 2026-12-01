"""Seeded scenario generation (owned by A).

Layout: random obstacles at `density`, plus full-height gated walls (narrow + wide gap) on
grids of at least 8 x 10, so shortest paths and safe paths genuinely differ.

Same (seed, rows, cols, density) always gives the identical grid. Every scenario
is guaranteed solvable (a 4-connected path from start to goal exists).
"""
from __future__ import annotations

import re
from collections import deque

import numpy as np

from shared.constants import (
    DEFAULT_COLS,
    DEFAULT_DENSITY,
    DEFAULT_ROWS,
    ENDPOINT_CLEAR_RADIUS,
    GATE_MIN_SEPARATION,
    GATE_WIDE_WIDTH,
    GRID_FREE,
    GRID_OBSTACLE,
)

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right (fixed order => deterministic)
_ID_RE = re.compile(r"^s(-?\d+)-(\d+)x(\d+)-d(\d+)$")
MAX_ATTEMPTS = 25


def make_scenario_id(seed: int, rows: int, cols: int, density: float) -> str:
    return f"s{seed}-{rows}x{cols}-d{round(density * 100)}"


def parse_scenario_id(scenario_id: str) -> tuple[int, int, int, float]:
    """Inverse of make_scenario_id. Raises ValueError on a malformed id."""
    m = _ID_RE.match(scenario_id)
    if not m:
        raise ValueError(f"malformed scenario_id: {scenario_id!r}")
    seed, rows, cols, d = m.groups()
    return int(seed), int(rows), int(cols), int(d) / 100.0


def is_solvable(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> bool:
    """BFS reachability, 4-connected."""
    rows, cols = grid.shape
    if grid[start] != GRID_FREE or grid[goal] != GRID_FREE:
        return False
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        if (r, c) == goal:
            return True
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == GRID_FREE and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append((nr, nc))
    return False


def _clear_endpoints(grid: np.ndarray, start, goal) -> None:
    """Force a square free zone (Chebyshev radius ENDPOINT_CLEAR_RADIUS) around start and goal."""
    rows, cols = grid.shape
    k = ENDPOINT_CLEAR_RADIUS
    for r0, c0 in (start, goal):
        grid[max(0, r0 - k): min(rows, r0 + k + 1), max(0, c0 - k): min(cols, c0 + k + 1)] = GRID_FREE


def _add_gated_walls(grid: np.ndarray, rng: np.random.Generator) -> None:
    """Add full-height vertical walls, each with a NARROW gap (1 cell) near the straight
    start-to-goal line and a WIDE gap (GATE_WIDE_WIDTH cells) well away from it.

    The shortest path squeezes through the narrow gaps (low clearance); a safer path
    detours through the wide gaps (higher clearance, somewhat longer). That is the
    efficiency-vs-safety tension the debate is about. Skipped on small grids.
    """
    rows, cols = grid.shape
    if rows < 8 or cols < 10:
        return
    wide = min(GATE_WIDE_WIDTH, rows - 2)
    n_walls = max(1, cols // 8)
    for i in range(n_walls):
        c = int(round(cols * (i + 1) / (n_walls + 1)))
        grid[:, c] = GRID_OBSTACLE
        diag = int(round((rows - 1) * c / (cols - 1)))  # row where the straight line crosses column c
        narrow = int(np.clip(diag + rng.integers(-1, 2), 1, rows - 2))
        grid[narrow, c] = GRID_FREE
        far = [r for r in range(1, rows - wide) if abs((r + wide // 2) - narrow) >= rows * GATE_MIN_SEPARATION]
        if far:
            r = int(rng.choice(far))
            grid[r: r + wide, c] = GRID_FREE


def _carve_corridor(grid: np.ndarray, rng: np.random.Generator, start, goal) -> None:
    """Clear a random monotone staircase from start to goal (fallback so we always terminate)."""
    r, c = start
    grid[r, c] = GRID_FREE
    while (r, c) != goal:
        can_down, can_right = r < goal[0], c < goal[1]
        go_down = can_down and (not can_right or rng.random() < 0.5)
        if go_down:
            r += 1
        else:
            c += 1
        grid[r, c] = GRID_FREE


def generate_scenario(
    seed: int,
    rows: int = DEFAULT_ROWS,
    cols: int = DEFAULT_COLS,
    density: float = DEFAULT_DENSITY,
) -> dict:
    """Return a Scenario-shaped dict (see shared.schemas.Scenario).

    Start is (0, 0) and goal is (rows-1, cols-1). A free zone of radius
    ENDPOINT_CLEAR_RADIUS is forced around both, so neither endpoint is ever boxed in.
    """
    if rows < 3 or cols < 3:
        raise ValueError("rows and cols must be >= 3")
    if not 0.0 <= density < 1.0:
        raise ValueError("density must be in [0, 1)")

    rng = np.random.default_rng(seed)
    start, goal = (0, 0), (rows - 1, cols - 1)

    grid = np.zeros((rows, cols), dtype=int)
    for _ in range(MAX_ATTEMPTS):
        grid = (rng.random((rows, cols)) < density).astype(int)
        _add_gated_walls(grid, rng)
        _clear_endpoints(grid, start, goal)
        if is_solvable(grid, start, goal):
            break
    else:
        _carve_corridor(grid, rng, start, goal)

    return {
        "scenario_id": make_scenario_id(seed, rows, cols, density),
        "seed": int(seed),
        "rows": int(rows),
        "cols": int(cols),
        "density": float(density),
        "grid": grid.tolist(),
        "start": [start[0], start[1]],
        "goal": [goal[0], goal[1]],
    }


def grid_array(scenario: dict) -> np.ndarray:
    return np.asarray(scenario["grid"], dtype=int)


def render_ascii(scenario: dict, path: list | None = None) -> str:
    """Tiny text rendering for debugging: '#' obstacle, '.' free, '*' path, S/G endpoints."""
    grid = grid_array(scenario)
    on_path = {tuple(c) for c in (path or [])}
    sr, sc = scenario["start"]
    gr, gc = scenario["goal"]
    lines = []
    for r in range(grid.shape[0]):
        row = []
        for c in range(grid.shape[1]):
            if (r, c) == (sr, sc):
                row.append("S")
            elif (r, c) == (gr, gc):
                row.append("G")
            elif grid[r, c] == GRID_OBSTACLE:
                row.append("#")
            elif (r, c) in on_path:
                row.append("*")
            else:
                row.append(".")
        lines.append("".join(row))
    return "\n".join(lines)