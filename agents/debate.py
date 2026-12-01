"""Run one debate condition end to end (owned by B). Pydantic-free; runner.py wraps the result.

    condition (b) debate_no_verify : agents debate without verify tools, evidence gate, verification
                                     retries, code gate or judge number check
    condition (c) robodebate       : the full system

Flow: reference A* (for the length budget) -> graph (propose, critique, rebut, revise, verify, judge)
-> winner's path -> the RUNNER verifies the final path itself (not counted as an agent tool call).
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Optional

from agents import graph
from agents.baseline import AgentOutcome
from agents.logging_utils import RunLogger
from agents.nodes import Deps, make_nodes
from agents.scenario_utils import ensure_scenario
from agents.state_utils import AGENTS, latest_proposals, load_rubric
from shared.constants import LENGTH_BUDGET_RATIO


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def execute_graph(state: dict, nodes: dict, engine: str, run_id: str, checkpoint_path: Optional[str]) -> dict:
    """auto: LangGraph (+ SQLite checkpoints when available) if installed, else the built-in walker."""
    if engine == "walk" or (engine == "auto" and not _has("langgraph")):
        return graph.walk(state, nodes)[0]
    cp = checkpoint_path if _has("langgraph.checkpoint.sqlite") else None
    return graph.run_graph(state, run_id, cp, nodes)


def run_debate_condition(scenario_id: str, condition: str, llm, tools, logger: Optional[RunLogger] = None, *,
                         engine: str = "auto", checkpoint_path: Optional[str] = None, max_steps: Optional[dict] = None,
                         budget_ratio: float = LENGTH_BUDGET_RATIO, rubric: Optional[dict] = None, run_id: str = "run") -> AgentOutcome:
    if condition not in ("debate_no_verify", "robodebate"):
        raise ValueError(f"not a debate condition: {condition!r}")
    log = logger or RunLogger("unlogged", enabled=False)
    calls_before = llm.stats["calls"]
    outcome = AgentOutcome(scenario_id=scenario_id, condition=condition)
    scenario = ensure_scenario(tools, scenario_id)

    ref = tools.call("plan_astar", {"scenario_id": scenario_id, "heuristic_weight": 1.0})  # runner reference, not an agent call
    if "error" in ref or not ref.get("found"):
        outcome.error = f"reference A* failed: {ref.get('error', 'no path')}"
        return outcome
    optimal, budget = ref["length"], math.ceil(budget_ratio * ref["length"])
    log.event("debate", "message", {"note": "debate started", "condition": condition, "optimal_length": optimal, "length_budget": budget})

    deps = Deps(llm=llm, tools=tools, logger=log, scenario=scenario, rubric=rubric or load_rubric(), verify_enabled=condition == "robodebate",
                **({"max_steps": max_steps} if max_steps else {}))
    state = graph.initial_state(scenario_id, condition, optimal_length=optimal, length_budget=budget)
    final = execute_graph(state, make_nodes(deps), engine, run_id, checkpoint_path)

    verdict = final.get("verdict") or {}
    winner = verdict.get("winner")
    outcome.verdict, outcome.winner, outcome.state = verdict or None, winner, final
    outcome.notes = list(final.get("errors", []))
    if winner in AGENTS:
        p = latest_proposals(final)[winner]
        outcome.final_path, outcome.planner_result_ref, outcome.proposal = p["path"], p["planner_result_ref"], p
    else:
        outcome.error = "no winner: " + (verdict.get("rationale") or "the debate produced no verdict")
        if outcome.notes:
            outcome.error += " | " + "; ".join(outcome.notes)[:300]

    verify = tools.call("verify_path", {"scenario_id": scenario_id, "path": outcome.final_path})  # runner's own check
    if "error" in verify:
        outcome.error = (outcome.error or "") + f" | final verification failed: {verify['error']}"
    else:
        outcome.final_verify_ref = verify["result_id"]
    outcome.tool_calls, outcome.llm_calls = deps.tool_calls, llm.stats["calls"] - calls_before
    log.event("debate", "verdict", {"winner": winner, "final_verify_ref": outcome.final_verify_ref, "error": outcome.error,
                                    "llm_calls": outcome.llm_calls, "tool_calls": outcome.tool_calls, "retries": final.get("retries"),
                                    "trace": final.get("trace"), "notes": outcome.notes})
    return outcome
