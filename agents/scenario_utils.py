"""Scenario helpers for the agent layer (owned by B).

Kept separate from backend/ on purpose: agents only touch the grid through MCP tools.
"""
from __future__ import annotations

import re

_ID_RE = re.compile(r"^s(-?\d+)-(\d+)x(\d+)-d(\d+)$")


def parse_scenario_id(scenario_id: str) -> tuple[int, int, int, float]:
    """'s21-20x20-d5' -> (seed, rows, cols, density). Raises ValueError if malformed."""
    m = _ID_RE.match(scenario_id)
    if not m:
        raise ValueError(f"malformed scenario_id: {scenario_id!r} (expected like 's21-20x20-d5')")
    seed, rows, cols, d = m.groups()
    return int(seed), int(rows), int(cols), int(d) / 100.0


def ensure_scenario(tools, scenario_id: str) -> dict:
    """Make sure the tool server knows this scenario and return it. Idempotent and deterministic."""
    seed, rows, cols, density = parse_scenario_id(scenario_id)
    scenario = tools.call("get_scenario", {"seed": seed, "rows": rows, "cols": cols, "density": density})
    if "error" in scenario:
        raise RuntimeError(f"get_scenario failed: {scenario['error']}")
    if scenario["scenario_id"] != scenario_id:
        raise RuntimeError(
            f"tool server returned scenario {scenario['scenario_id']!r} but {scenario_id!r} was requested "
            "(is TOOL_BACKEND=stub? the stub only serves one scenario)"
        )
    return scenario


def render_ascii(scenario: dict) -> str:
    """'#' obstacle, '.' free, S start, G goal. Row 0 is the top line, column 0 the left."""
    sr, sc = scenario["start"]
    gr, gc = scenario["goal"]
    lines = []
    for r, row in enumerate(scenario["grid"]):
        chars = []
        for c, v in enumerate(row):
            chars.append("S" if (r, c) == (sr, sc) else "G" if (r, c) == (gr, gc) else "#" if v else ".")
        lines.append("".join(chars))
    return "\n".join(lines)
