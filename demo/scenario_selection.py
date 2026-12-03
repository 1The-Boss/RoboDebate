"""Scenario selection helpers for live demonstrations."""
from __future__ import annotations

from secrets import randbelow
from typing import Callable, Optional

from backend.scenario import generate_scenario
from shared.constants import DEFAULT_COLS, DEFAULT_DENSITY, DEFAULT_ROWS

MAX_SEED = 2**31
MAX_RANDOM_ATTEMPTS = 32


def generate_random_scenario(
    previous_grid: Optional[list[list[int]]] = None,
    *,
    rows: int = DEFAULT_ROWS,
    cols: int = DEFAULT_COLS,
    density: float = DEFAULT_DENSITY,
    seed_factory: Optional[Callable[[int], int]] = None,
) -> dict:
    """Generate a random scenario, retrying if its map matches the previous run."""
    if seed_factory is None:
        seed_factory = randbelow

    for _ in range(MAX_RANDOM_ATTEMPTS):
        scenario = generate_scenario(int(seed_factory(MAX_SEED)), rows, cols, density)
        if scenario["grid"] != previous_grid:
            return scenario

    raise RuntimeError("Could not generate a map different from the previous run.")
