"""The animation re-runs each planner call; it must reproduce the logged path exactly."""
from pathlib import Path

import pytest

from backend.planners import astar, clearance_map, dijkstra_penalised
from backend.scenario import generate_scenario, grid_array
from demo.replay import build_replay, render_html, trace_search

LOGS = sorted(Path("logs").glob("robodebate-*.jsonl"))


@pytest.mark.skipif(not LOGS, reason="no saved debate logs")
def test_replay_matches_logged_paths():
    for log in LOGS:
        try:
            data = build_replay(log)
        except StopIteration:  # incomplete run: no proposal / verdict logged
            continue
        for rd in data["rounds"]:
            for agent in rd.values():
                assert agent["valid"] and agent["path"][0] == 0 and len(agent["path"]) == agent["length"] + 1


def test_render_html_escapes_script_markup_in_log_data():
    html = render_html({"message": "</script><script>alert(1)</script>"})
    assert html.count("</script>") == 1
    assert '"\\u003c/script\\u003e\\u003cscript\\u003e' in html


def test_trace_search_reproduces_clearance_tiebreak_and_budgeted_dijkstra():
    scenario = generate_scenario(21)
    grid = grid_array(scenario)
    start, goal = tuple(scenario["start"]), tuple(scenario["goal"])
    clear = clearance_map(grid)

    astar_result = astar(grid, start, goal, clearance=clear)
    order, path = trace_search(
        grid, start, goal, "plan_astar", {"heuristic_weight": 1.0},
        astar_result["path"], astar_result["nodes_expanded"],
    )
    assert path == astar_result["path"] and len(order) == astar_result["nodes_expanded"]

    budget = 44
    dijkstra_result = dijkstra_penalised(
        grid, start, goal, 4.0, budget, clear, enforce_budget=True,
    )
    order, path = trace_search(
        grid, start, goal, "plan_dijkstra", {"lam": 4.0, "length_budget": budget},
        dijkstra_result["path"], dijkstra_result["nodes_expanded"],
    )
    assert path == dijkstra_result["path"] and len(order) == dijkstra_result["nodes_expanded"]
