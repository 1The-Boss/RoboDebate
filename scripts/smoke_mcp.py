"""End-of-Day-1 sync check: talk to the REAL MCP server over stdio and exercise every tool.

    python scripts/smoke_mcp.py

Needs `pip install mcp` (client) and `fastmcp` or `mcp` (server side). If this passes, the
agent layer can run against the real backend.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.tool_client import MCPToolClient  # noqa: E402


def check(label, cond):
    print(("ok   " if cond else "FAIL ") + label)
    if not cond:
        raise SystemExit(1)


with MCPToolClient() as tools:
    sc = tools.call("get_scenario", {"seed": 21})
    check("get_scenario returns s21-20x20-d5", sc.get("scenario_id") == "s21-20x20-d5")
    sid = sc["scenario_id"]
    a = tools.call("plan_astar", {"scenario_id": sid})
    check("plan_astar finds a 38-move path", a.get("found") and a["length"] == 38)
    d = tools.call("plan_dijkstra", {"scenario_id": sid, "lam": 16, "length_budget": 45})
    check("plan_dijkstra within budget", d.get("found") and d["within_budget"] is True)
    v = tools.call("verify_path", {"scenario_id": sid, "path": a["path"]})
    check("verify_path says valid", v.get("valid") is True)
    c = tools.call("compare_paths", {"scenario_id": sid, "path_a": a["path"], "path_b": d["path"]})
    check("compare_paths: a shorter, b safer", c.get("shorter") == "a" and c.get("safer") == "b")
    check("get_result round-trips", tools.call("get_result", {"result_id": a["result_id"]}).get("length") == 38)
    check("bad id gives RESULT_NOT_FOUND", tools.call("get_result", {"result_id": "res_astar_9999"}).get("error", {}).get("code") == "RESULT_NOT_FOUND")
print("\nMCP server OK")
