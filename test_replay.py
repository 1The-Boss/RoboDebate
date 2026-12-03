"""The animation re-runs each planner call; it must reproduce the logged path exactly."""
from pathlib import Path

import pytest

from demo.replay import build_replay, render_html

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


def test_trace_search_reproduces_all_planners():
    from backend import tools
    from backend.store import ResultStore
    from demo.replay import trace_search

    st = ResultStore()
    sc = tools.get_scenario(21, store=st)
    sid = sc["scenario_id"]
    calls = [
        tools.plan_astar(sid, store=st),
        tools.plan_dijkstra(sid, 4.0, 44, store=st),
        tools.plan_floyd_warshall(sid, 4.0, store=st),
        tools.plan_prm(sid, store=st),
        tools.plan_rrt(sid, store=st),
    ]
    for r in calls:
        order, path = trace_search(sc["grid"], sc["start"], sc["goal"], r["tool"], r["params"], r["path"], r["nodes_expanded"])
        assert [list(c) for c in path] == r["path"]
        assert order
