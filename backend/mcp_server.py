"""MCP server exposing the planner and verifier tools (owned by A).

Run:      python -m backend.mcp_server          (stdio transport)
Inspect:  fastmcp dev backend/mcp_server.py     (interactive tool inspector)

The tool docstrings below are what the LLM agents read, so keep them precise.
`build_server()` imports FastMCP lazily so this module can be imported (and the
tool functions tested) without an MCP library installed.
"""
from __future__ import annotations

from typing import Optional

from backend import tools
from shared.constants import DEFAULT_COLS, DEFAULT_DENSITY, DEFAULT_ROWS


def get_scenario(seed: int, rows: int = DEFAULT_ROWS, cols: int = DEFAULT_COLS, density: float = DEFAULT_DENSITY) -> dict:
    """Create (deterministically) and register a grid scenario, and return it.

    Grid cells: 0 = free, 1 = obstacle. Coordinates are [row, col]. Movement is 4-connected.
    The returned `scenario_id` is what every other tool takes.
    """
    return tools.get_scenario(seed, rows, cols, density)


def plan_astar(scenario_id: str, heuristic_weight: float = 1.0) -> dict:
    """Plan a path with A* (Manhattan heuristic), minimising number of moves.

    heuristic_weight >= 1.0. 1.0 gives a shortest path and breaks equal-length ties toward
    higher clearance; larger values search faster but may return a longer path. Returns path,
    length, cost (== length), nodes_expanded and a result_id you can cite as evidence.
    """
    return tools.plan_astar(scenario_id, heuristic_weight)


def plan_dijkstra(scenario_id: str, lam: float, length_budget: Optional[int] = None) -> dict:
    """Plan a safer path with Dijkstra on a clearance-penalised cost map.

    Entering a cell costs 1 + lam / (clearance + 0.5). With lam > 0 and a length_budget,
    it returns the path with the fewest cells below the safety margin among paths that fit,
    breaking ties by penalised cost. If none fit, it falls back to ordinary Dijkstra and
    reports within_budget=false. With no budget or lam=0, it runs ordinary Dijkstra.
    """
    return tools.plan_dijkstra(scenario_id, lam, length_budget)


def verify_path(scenario_id: str, path: list[list[int]]) -> dict:
    """Check a path against the grid and compute its metrics. Never errors on a bad path.

    `valid` is False for any hard violation (wrong endpoints, out of bounds, obstacle cell,
    non-adjacent step); `first_violation_cell` is the first such cell. Clearance metrics are
    soft: `first_low_clearance_cell` is the first cell with clearance below the safety margin.
    """
    return tools.verify_path(scenario_id, path)


def compare_paths(scenario_id: str, path_a: list[list[int]], path_b: list[list[int]]) -> dict:
    """Verify two paths and report which is shorter and which is safer (a, b or tie), with deltas (a - b)."""
    return tools.compare_paths(scenario_id, path_a, path_b)


def get_result(result_id: str) -> dict:
    """Fetch a stored tool result by its result_id (used to check cited evidence)."""
    return tools.get_result(result_id)


TOOL_FUNCTIONS = [get_scenario, plan_astar, plan_dijkstra, verify_path, compare_paths, get_result]


def build_server():
    try:
        from fastmcp import FastMCP
    except ImportError:  # official SDK fallback: pip install mcp
        from mcp.server.fastmcp import FastMCP
    server = FastMCP("robodebate")
    for fn in TOOL_FUNCTIONS:
        server.tool()(fn)
    return server


if __name__ == "__main__":
    build_server().run(transport="stdio", show_banner=False)
