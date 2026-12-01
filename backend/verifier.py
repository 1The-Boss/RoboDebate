"""Path verifier (owned by A). Pure function; the MCP layer adds result ids.

Hard violations (make `valid` False): bad endpoint, out of bounds, obstacle,
non-adjacent step. Clearance metrics are SOFT: they never affect `valid`.

Clearance metrics are computed over the path's INTERIOR cells (everything except
start and goal), because the endpoints are fixed and the agent cannot choose them.
If the path has no interior cells, all of its cells are used.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from backend.planners import clearance_map, shortest_length
from shared.constants import (
    CLEARANCE_EPS,
    DEFAULT_LAMBDA,
    GRID_OBSTACLE,
    SAFETY_MARGIN,
)


def normalize_path(path) -> list[tuple[int, int]]:
    """Coerce [[r, c], ...] to a list of int tuples. Raises ValueError if malformed."""
    if not isinstance(path, (list, tuple)):
        raise ValueError("path must be a list of [row, col] cells")
    cells = []
    for i, cell in enumerate(path):
        if not isinstance(cell, (list, tuple)) or len(cell) != 2:
            raise ValueError(f"path[{i}] must be [row, col], got {cell!r}")
        r, c = cell
        if isinstance(r, bool) or isinstance(c, bool) or not isinstance(r, (int, np.integer)) or not isinstance(c, (int, np.integer)):
            raise ValueError(f"path[{i}] must contain integers, got {cell!r}")
        cells.append((int(r), int(c)))
    return cells


def verify_path(
    scenario: dict,
    path,
    clearance: Optional[np.ndarray] = None,
    optimal_length: Optional[int] = None,
) -> dict:
    """Return a VerifyResult-shaped dict WITHOUT `result_id` (the store assigns it)."""
    cells = normalize_path(path)
    grid = np.asarray(scenario["grid"], dtype=int)
    rows, cols = grid.shape
    start = tuple(scenario["start"])
    goal = tuple(scenario["goal"])
    clear = clearance_map(grid) if clearance is None else clearance
    if optimal_length is None:
        optimal_length = shortest_length(grid, start, goal)
    if optimal_length is None:
        raise ValueError("scenario has no solution")  # generator guarantees this never happens

    violations: list[dict] = []
    collisions: list[tuple[int, int]] = []

    def add(kind: str, cell, idx: int) -> None:
        violations.append({"type": kind, "cell": [int(cell[0]), int(cell[1])], "step_index": idx})

    if not cells:
        add("bad_endpoint", start, 0)
    else:
        if cells[0] != start:
            add("bad_endpoint", cells[0], 0)
        if cells[-1] != goal:
            add("bad_endpoint", cells[-1], len(cells) - 1)

    cell_clear: list[float] = []
    for i, (r, c) in enumerate(cells):
        in_bounds = 0 <= r < rows and 0 <= c < cols
        if not in_bounds:
            add("out_of_bounds", (r, c), i)
            collisions.append((r, c))
            cell_clear.append(0.0)
        else:
            if grid[r, c] == GRID_OBSTACLE:
                add("obstacle", (r, c), i)
                collisions.append((r, c))
            cell_clear.append(float(clear[r, c]))
        if i > 0:
            pr, pc = cells[i - 1]
            if abs(r - pr) + abs(c - pc) != 1:
                add("non_adjacent_step", (r, c), i)

    violations.sort(key=lambda v: v["step_index"])  # stable: keeps insertion order within a step
    valid = not violations
    length = max(len(cells) - 1, 0)

    # clearance metrics over interior cells (see module docstring)
    metric_idx = list(range(1, len(cells) - 1)) if len(cells) > 2 else list(range(len(cells)))
    metric_clear = [cell_clear[i] for i in metric_idx]
    min_clear = min(metric_clear) if metric_clear else 0.0
    mean_clear = float(np.mean(metric_clear)) if metric_clear else 0.0
    below = [i for i in metric_idx if cell_clear[i] < SAFETY_MARGIN]
    first_low = None if not below else [cells[below[0]][0], cells[below[0]][1]]

    # canonical weighted cost: every ENTERED cell (all but the first)
    weighted = sum(1.0 + DEFAULT_LAMBDA / (cell_clear[i] + CLEARANCE_EPS) for i in range(1, len(cells)))

    return {
        "scenario_id": scenario["scenario_id"],
        "valid": valid,
        "collisions": [[r, c] for r, c in collisions],
        "violations": violations,
        "first_violation_cell": violations[0]["cell"] if violations else None,
        "length": length,
        "optimal_length": int(optimal_length),
        "length_ratio_vs_optimal": round(length / optimal_length, 4) if valid and optimal_length else None,
        "weighted_cost": round(float(weighted), 4),
        "min_clearance": round(float(min_clear), 4),
        "mean_clearance": round(mean_clear, 4),
        "meets_margin": bool(metric_clear) and min_clear >= SAFETY_MARGIN,
        "cells_below_margin": len(below),
        "first_low_clearance_cell": first_low,
    }