"""Shared constants. No third-party imports on purpose, so the backend core
(grids, planners, verifier) runs without pydantic installed.

`shared/schemas.py` re-exports everything here, so `from shared.schemas import X` still works.
"""
from __future__ import annotations

import os
import re

GRID_FREE = 0
GRID_OBSTACLE = 1
CONNECTIVITY = 4

SAFETY_MARGIN = 2.0      # cells; clearance below this counts as "unsafe"
CLEARANCE_EPS = 0.5      # avoids divide-by-zero in the penalised cost
DEFAULT_LAMBDA = 4.0     # canonical lambda used by the verifier's weighted_cost
DEFAULT_ROWS = 20
DEFAULT_COLS = 20
DEFAULT_DENSITY = 0.05  # random-obstacle density ON TOP of the gated walls (see backend/scenario.py)
MAX_REVISION_RETRIES = 2
LENGTH_BUDGET_RATIO = float(os.environ.get("LENGTH_BUDGET_RATIO", "1.15"))  # max path length = ceil(ratio x shortest); set LENGTH_BUDGET_RATIO in .env to change
ENDPOINT_CLEAR_RADIUS = 2  # cells around start and goal forced free, so endpoints are never boxed in
GATE_WIDE_WIDTH = 5        # rows in the wide gap of each gated wall
GATE_MIN_SEPARATION = 0.3  # wide gap is at least this fraction of the grid height away from the narrow gap

# res_<kind>_<counter>, e.g. res_verify_0012
RESULT_ID_PATTERN = r"^res_(astar|dijkstra|fw|prm|rrt|recommend|verify|compare)_\d{4,}$"
_RESULT_ID_RE = re.compile(RESULT_ID_PATTERN)


def is_result_id(value: object) -> bool:
    """True if `value` looks like a tool result id."""
    return isinstance(value, str) and _RESULT_ID_RE.match(value) is not None