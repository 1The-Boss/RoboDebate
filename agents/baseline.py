"""Single-agent baseline, condition (a) (owned by B).

One LLM agent with tool access and no debate. The final path is ALWAYS copied from the
planner result the agent cites, so it cannot invent a path. The runner (not the agent)
then verifies the final path; those calls are not counted as agent tool calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from agents.llm import LLMOutputError, TransientLLMError
from agents.logging_utils import RunLogger
from agents.messages import parse_proposal_draft
from agents.prompts import baseline as prompts
from agents.scenario_utils import ensure_scenario
from agents.tool_loop import AgentLoopError, run_tool_agent

ALLOWED_TOOLS = ("plan_astar", "plan_dijkstra", "plan_floyd_warshall", "plan_prm", "plan_rrt", "recommend_planner", "verify_path", "compare_paths", "get_result")


@dataclass
class AgentOutcome:
    """Plain-Python result of one run; runner.py wraps it into shared.schemas.RunResult."""

    scenario_id: str
    condition: str
    final_path: list = field(default_factory=list)
    planner_result_ref: Optional[str] = None
    final_verify_ref: Optional[str] = None
    proposal: Optional[dict] = None
    winner: Optional[str] = None
    llm_calls: int = 0
    tool_calls: int = 0
    error: Optional[str] = None
    state: Optional[dict] = None
    verdict: Optional[dict] = None
    notes: list[str] = field(default_factory=list)


def planner_path(tools, ref: str, scenario_id: str) -> tuple[Optional[dict], Optional[str]]:
    """Fetch the cited planner result and check it is usable. Returns (result, error)."""
    res = tools.call("get_result", {"result_id": ref})
    if "error" in res:
        return None, f"cited planner_result_ref {ref!r} does not exist"
    if res.get("tool") not in ("plan_astar", "plan_dijkstra", "plan_floyd_warshall", "plan_prm", "plan_rrt"):
        return None, f"{ref!r} is not a planner result"
    if res.get("scenario_id") != scenario_id:
        return None, f"{ref!r} belongs to a different scenario"
    if not res.get("found") or not res.get("path"):
        return None, f"{ref!r} found no path"
    return res, None


def run_single_agent(scenario_id: str, llm, tools, logger: Optional[RunLogger] = None, max_steps: int = 6) -> AgentOutcome:
    log = logger or RunLogger("unlogged", enabled=False)
    calls_before = llm.stats["calls"]
    outcome = AgentOutcome(scenario_id=scenario_id, condition="single_agent")
    scenario = ensure_scenario(tools, scenario_id)
    log.event("baseline", "message", {"scenario_id": scenario_id, "note": "single-agent baseline started"})

    counters: dict = {"tool_calls": 0}
    try:
        loop = run_tool_agent(
            llm=llm, tools=tools, scenario_id=scenario_id,
            system=prompts.SYSTEM, user=prompts.build_user_prompt(scenario),
            final_parser=parse_proposal_draft, allowed_tools=ALLOWED_TOOLS,
            max_steps=max_steps, logger=log, node="baseline", counters=counters,
        )
        draft = loop.final
        result, problem = planner_path(tools, draft.planner_result_ref, scenario_id)
        if problem:
            outcome.error = problem
        else:
            outcome.planner_result_ref = draft.planner_result_ref
            outcome.final_path = result["path"]
            outcome.proposal = {
                "agent": "single", "round": 0,
                "planner_result_ref": draft.planner_result_ref,
                "path": result["path"],
                "params": result["params"],  # ground truth from the tool, not the agent's claim
                "justification": draft.justification,
                "claimed_metrics": draft.claimed_metrics,
            }
    except (AgentLoopError, LLMOutputError, TransientLLMError) as exc:
        outcome.error = f"{type(exc).__name__}: {exc}"
        log.event("baseline", "error", {"error": outcome.error})

    outcome.tool_calls = counters["tool_calls"]  # also correct when the loop failed part-way

    # The runner verifies whatever we ended up with (an empty path verifies as invalid).
    verify = tools.call("verify_path", {"scenario_id": scenario_id, "path": outcome.final_path})
    if "error" in verify:
        outcome.error = (outcome.error or "") + f" | final verification failed: {verify['error']}"
    else:
        outcome.final_verify_ref = verify["result_id"]
        if outcome.proposal:
            outcome.proposal["verify_result_ref"] = verify["result_id"]
    outcome.llm_calls = llm.stats["calls"] - calls_before
    log.event("baseline", "verdict", {"final_verify_ref": outcome.final_verify_ref, "error": outcome.error,
                                      "llm_calls": outcome.llm_calls, "tool_calls": outcome.tool_calls})
    return outcome
