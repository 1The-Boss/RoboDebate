"""Animated replay of a saved debate (owned by B).

    python -m demo.replay logs/<run>.jsonl --out replay.html     # standalone page, no server needed

Search traces are not in the logs, so each proposal's planner call is re-run here with the same
grid and parameters while recording the order cells are expanded. `build_replay` checks the re-run
reproduces the logged path, so the animation can never show a path the agents did not get.
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np

from agents.logging_utils import read_log
from backend.planners import _neighbors, _reconstruct, astar, clearance_map, dijkstra_penalised, shortest_length
from backend.scenario import generate_scenario, parse_scenario_id
from backend.verifier import verify_path
from shared.constants import CLEARANCE_EPS, LENGTH_BUDGET_RATIO, SAFETY_MARGIN

HERE = Path(__file__).resolve().parent
RUBRIC = HERE.parent / "agents" / "rubric.json"


def _trace_extra(grid, start, goal, tool: str, params: dict, clear=None) -> tuple[list, list]:
    """Floyd-Warshall / PRM / RRT: re-run the planner with the logged parameters (they are deterministic)."""
    from backend.planners_extra import floyd_warshall, prm, rrt

    if tool == "plan_floyd_warshall":
        res = floyd_warshall(grid, start, goal, float(params.get("lam", 0.0)), clear)
    elif tool == "plan_prm":
        res = prm(grid, start, goal, n_samples=int(params.get("n_samples", 120)), seed=int(params.get("seed", 0)))
    else:
        res = rrt(grid, start, goal, max_iter=int(params.get("max_iter", 3000)), seed=int(params.get("seed", 0)))
    return res["trace"], [tuple(c) for c in res["path"]]


def _legacy_heap_search(grid, start, goal, clear, *, use_astar: bool, safest_shortest: bool = False, w: float = 1.0, lam: float = 0.0):
    """Legacy search replay for logs recorded before planner heuristic improvements."""
    h = (lambda c: abs(c[0] - goal[0]) + abs(c[1] - goal[1])) if safest_shortest else (
        lambda c: w * (abs(c[0] - goal[0]) + abs(c[1] - goal[1])) if use_astar else 0.0
    )
    if safest_shortest:
        best, initial_g = {start: (0, 0.0)}, (0, 0.0)
        heap = [(h(start), 0.0, 0, initial_g, start)]
    else:
        best, initial_g = {start: 0.0}, 0.0
        heap = [(h(start), h(start), 0, initial_g, start)]
    parent, order, counter = {start: None}, [], 0
    while heap:
        _, _, _, g, cell = heapq.heappop(heap)
        if g > best[cell]:
            continue
        order.append(cell)
        if cell == goal:
            return order, _reconstruct(parent, goal)
        for nb in _neighbors(grid, cell):
            if safest_shortest:
                ng = (g[0] + 1, g[1] + 1.0 / (float(clear[nb]) + CLEARANCE_EPS))
                priority = (ng[0] + h(nb), ng[1], counter + 1, ng, nb)
            else:
                ng = g + (1.0 if use_astar else 1.0 + lam / (float(clear[nb]) + CLEARANCE_EPS))
                priority = (ng + h(nb), h(nb), counter + 1, ng, nb)
            if ng < best.get(nb, (float("inf"), float("inf")) if safest_shortest else float("inf")):
                best[nb], parent[nb] = ng, cell
                counter += 1
                heapq.heappush(heap, priority)
    return order, []


def _legacy_layered_budget(grid, start, goal, lam: float, budget: int, clear):
    """Legacy layered DP replay for older budgeted-Dijkstra logs."""
    layers = [{start: (0, 0.0, None)}]
    order = []
    for _ in range(min(max(int(budget), 0), max(0, grid.size - 1))):
        nxt = {}
        for cell, (unsafe, pen, _) in layers[-1].items():
            order.append(cell)
            for nb in _neighbors(grid, cell):
                u = unsafe + (1 if nb != goal and clear[nb] < SAFETY_MARGIN else 0)
                p = pen + 1.0 + lam / (float(clear[nb]) + CLEARANCE_EPS)
                cur = nxt.get(nb)
                if cur is None or (u, p) < (cur[0], cur[1]):
                    nxt[nb] = (u, p, cell)
        layers.append(nxt)
    best = min(((layer[goal][0], layer[goal][1], k) for k, layer in enumerate(layers) if goal in layer), default=None)
    if best is None:
        return None
    path, cell = [goal], goal
    for k in range(best[2], 0, -1):
        cell = layers[k][cell][2]
        path.append(cell)
    path.reverse()
    return order, path


def _trace_frontier(grid, start, goal, lam: float, budget: int, clear) -> tuple[list, list] | None:
    """Frontier expansion replay for intermediate logs that paired layered DP with BFS-frontier visualization."""
    res = dijkstra_penalised(grid, start, goal, lam, budget, clear, enforce_budget=True)
    if not res["found"]:
        return None
    order, seen, frontier = [start], {start}, {start}
    while goal not in frontier and len(order) < grid.size * 2:
        frontier = {nb for c in frontier for nb in _neighbors(grid, c)}
        for c in sorted(frontier - seen):
            order.append(c)
        seen |= frontier
    return order, [tuple(c) for c in res["path"]]


def trace_search(
    grid, start, goal, tool: str, params: dict, expected_path=None, expected_expanded=None
) -> tuple[list, list]:
    """Re-run a planner variant that matches the saved path and expansion count."""
    grid, start, goal = np.asarray(grid, dtype=int), tuple(start), tuple(goal)
    clear = clearance_map(grid)
    if tool in ("plan_floyd_warshall", "plan_prm", "plan_rrt"):
        return _trace_extra(grid, start, goal, tool, params, clear)

    candidates = []
    if tool == "plan_astar":
        w = float(params.get("heuristic_weight", 1.0))
        order: list = []
        res = astar(grid, start, goal, w, clear, trace=order)
        candidates.append((order, res["path"]))
        if w == 1.0:
            candidates.append(_legacy_heap_search(grid, start, goal, clear, use_astar=True, safest_shortest=True))
        candidates.append(_legacy_heap_search(grid, start, goal, clear, use_astar=True, w=w))
    elif tool == "plan_dijkstra":
        lam = float(params.get("lam", 0.0))
        raw_budget = params.get("length_budget")
        budget = None if raw_budget is None else int(raw_budget)
        order = []
        res = dijkstra_penalised(grid, start, goal, lam, budget, clear, enforce_budget=budget is not None, trace=order)
        candidates.append((order, res["path"]))
        if lam > 0 and budget is not None:
            legacy_dp = _legacy_layered_budget(grid, start, goal, lam, budget, clear)
            if legacy_dp is not None:
                candidates.append(legacy_dp)
        candidates.append(_legacy_heap_search(grid, start, goal, clear, use_astar=False, lam=lam))
        eff_budget = budget if budget is not None else int((shortest_length(grid, start, goal) or 0) * LENGTH_BUDGET_RATIO)
        if lam > 0 and eff_budget > 0:
            frontier = _trace_frontier(grid, start, goal, lam, eff_budget, clear)
            if frontier is not None:
                candidates.append(frontier)
    else:
        raise ValueError(f"unknown planner tool {tool!r}")

    if expected_path is not None:
        expected = [list(cell) for cell in expected_path]
        for order, path in candidates:
            if [list(cell) for cell in path] == expected and (
                expected_expanded is None or len(order) == expected_expanded
            ):
                return order, path
        for order, path in candidates:
            if [list(cell) for cell in path] == expected:
                return order, path
        raise ValueError(f"no planner replay matched the saved path for {tool}")
    return candidates[0]


def build_replay(log_path) -> dict:
    events = list(read_log(log_path))
    results = {e["payload"]["result"]["result_id"]: e["payload"]["result"]
               for e in events if e["kind"] == "tool_result" and "result_id" in e["payload"].get("result", {})}
    start_ev = next(e["payload"] for e in events if e["payload"].get("note") == "debate started")
    sid = next(r["scenario_id"] for r in results.values() if "scenario_id" in r)
    sc = generate_scenario(*parse_scenario_id(sid))
    clear = clearance_map(sc["grid"])
    optimal = start_ev["optimal_length"]
    cols, flat = sc["cols"], (lambda cells: [r * cols + c for r, c in cells])

    rounds: dict[int, dict] = {}
    for e in events:
        p = e["payload"]
        if e["kind"] != "message" or p.get("stage") != "proposal":
            continue
        planner = results[p["planner_result_ref"]]
        order, path = trace_search(
            sc["grid"], sc["start"], sc["goal"], planner["tool"], planner["params"],
            planner["path"], planner["nodes_expanded"],
        )
        if [list(c) for c in path] != [list(c) for c in planner["path"]]:
            raise ValueError(f"re-run of {planner['result_id']} does not match the logged path")
        v = verify_path(sc, path, clearance=clear, optimal_length=optimal)
        rounds.setdefault(p["round"], {})[p["agent"]] = {
            "tool": planner["tool"], "params": planner["params"], "trace": flat(order), "path": flat(path),
            "length": planner["length"], "expanded": planner["nodes_expanded"], "text": p["justification"],
            "min_clearance": v["min_clearance"], "unsafe": v["cells_below_margin"], "valid": v["valid"]}

    claims, rebuttals = [], []
    for i, e in enumerate(events):
        p = e["payload"]
        if e["kind"] == "gate" and "claims" in p and "author" in p:
            msg = next(m for m in reversed(events[:i]) if m["node"] == e["node"] and "claims" in m["payload"].get("final", {}))
            claims.append({"author": p["author"], "target": p["target"], "claims": [
                {"text": c["text"], "status": g["status"]} for c, g in zip(msg["payload"]["final"]["claims"], p["claims"])]})
        if e["kind"] == "message" and "responses" in p.get("final", {}):
            rebuttals.append({"author": e["node"].split(":")[1], "responses": [
                {"stance": r["stance"], "text": r["text"]} for r in p["final"]["responses"]]})

    verdict = next(e["payload"] for e in events if e["node"] == "judge" and e["kind"] == "verdict")
    rubric = json.loads(RUBRIC.read_text(encoding="utf-8"))
    final = {a: rounds[max(r for r in rounds if a in rounds[r])][a] for a in ("efficiency", "safety")}
    totals = verdict["meta"].get("totals") or {}
    rule = None
    if len(totals) == 2:  # rubric decision_rule: higher total wins; within 0.5, fewer cells below margin
        e_, s_ = totals["efficiency"], totals["safety"]
        close = abs(e_ - s_) < 0.5
        rule = ("efficiency" if final["efficiency"]["unsafe"] < final["safety"]["unsafe"] else "safety") if close else (
            "efficiency" if e_ > s_ else "safety")
    return {"scenario": {k: sc[k] for k in ("scenario_id", "rows", "cols", "grid", "start", "goal")},
            "optimal": optimal, "budget": start_ev["length_budget"],
            "rounds": [rounds[k] for k in sorted(rounds)], "critiques": claims, "rebuttals": rebuttals,
            "judge": {"winner": verdict["winner"], "scores": verdict["scores"], "totals": totals,
                      "weights": {k: v["weight"] for k, v in rubric["criteria"].items()},
                      "rule": rule, "rule_text": rubric["decision_rule"], "consistent": rule in (None, verdict["winner"]),
                      "rationale": verdict["rationale"], "disqualified": verdict["disqualified"]}}


def render_html(data: dict) -> str:
    page = (HERE / "replay.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return page.replace("/*DATA*/null", payload)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--out", default="replay.html")
    args = ap.parse_args(argv)
    Path(args.out).write_text(render_html(build_replay(args.log)), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
