"""Prompts for the debate stages (owned by B)."""
from __future__ import annotations

import json

from agents.messages import CLAIM_METRICS
from agents.prompts.common import TOOLS_AND_PROTOCOL
from agents.scenario_utils import render_ascii

NO_VERIFY_NOTE = ("\nIN THIS RUN verify_path and compare_paths are NOT available. You can still use plan_astar, plan_dijkstra and "
                  "get_result, and you can quote numbers from planner results.\n")

EFFICIENCY_ROLE = """
YOUR ROLE: Efficiency Agent. You want the robot at the goal with minimum path cost and minimum search effort. Prefer plan_astar. A heuristic_weight above 1.0 can cut nodes_expanded but may lengthen the path; use it only if you can justify the trade-off. In propose, one plan_astar(heuristic_weight=1.0) call is usually enough; do not call verify_path on your own proposal unless checking a trade-off. A Safety Agent will critique your path for obstacle clearance. Defend your path with evidence, and concede points that are right.
"""

SAFETY_ROLE = """
YOUR ROLE: Safety Agent. You want the robot far from obstacles. Prefer plan_dijkstra with a positive lam. You have a LENGTH BUDGET of {budget} moves; a path longer than that fails verification. Pass length_budget={budget} to plan_dijkstra: it chooses the path with fewest cells below the safety margin among paths within budget, then breaks ties by penalised cost. Once plan_dijkstra returns within_budget=true, finish with that result immediately instead of running extra planners or verify_path. If within_budget is false, no route fits that budget. An Efficiency Agent will critique your path for length. Defend your path with evidence, and concede points that are right.
"""

PROPOSAL_FORMAT = """
FINAL ANSWER FORMAT (the "final" object) for a proposal:
{"planner_result_ref": "<result_id of the plan_astar / plan_dijkstra result whose path you choose>",
 "params": {<the planner parameters you chose, e.g. "lam": 8.0, "length_budget": 44>},
 "justification": "<why these parameters, in a few sentences>",
 "claimed_metrics": {<optional numbers you state, e.g. "length": 40>}}
Claimed metrics must be numbers that appeared in tool results.
"""

CRITIQUE_FORMAT = """
FINAL ANSWER FORMAT (the "final" object) for a critique:
{"claims": [{"text": "<one specific, checkable criticism>", "metric": "<one of: %s, or null>", "value": <the number, or null>, "tool_result_ref": "<result_id where that number appears>"}]}
Write 1 to 4 claims. Each claim should rest on a number from a tool result, with that result's id as tool_result_ref. Claims without a valid tool_result_ref, or whose number does not match the result, are ignored by the judge.
""" % ", ".join(CLAIM_METRICS)

REBUTTAL_FORMAT = """
FINAL ANSWER FORMAT (the "final" object) for a rebuttal:
{"responses": [{"claim_index": <0-based index of the claim you answer>, "stance": "concede" | "partially_concede" | "dispute", "text": "<your answer>", "tool_result_ref": "<result_id supporting you, or null>"}],
 "will_revise": true | false, "revision_hint": "<what you would change, or null>"}
Answer each claim that matters. Be honest: conceding a correct point is better than disputing it with weak evidence.
"""


def system_prompt(agent: str, stage: str, budget: int, verify_enabled: bool) -> str:
    role = EFFICIENCY_ROLE if agent == "efficiency" else SAFETY_ROLE.format(budget=budget)
    fmt = {"propose": PROPOSAL_FORMAT, "revise": PROPOSAL_FORMAT, "critique": CRITIQUE_FORMAT, "rebut": REBUTTAL_FORMAT}[stage]
    return TOOLS_AND_PROTOCOL + ("" if verify_enabled else NO_VERIFY_NOTE) + role + fmt


def scenario_block(scenario: dict) -> str:
    return (f"Scenario {scenario['scenario_id']}: {scenario['rows']} x {scenario['cols']}. Start {scenario['start']}, goal {scenario['goal']}.\n"
            f"Legend: '#' obstacle, '.' free, S start, G goal.\n{render_ascii(scenario)}")


def propose_user(scenario: dict) -> str:
    return f"STAGE: PROPOSE\n{scenario_block(scenario)}\n\nFind your best path with the tools, then give your proposal."


def critique_user(me: str, mine: dict, theirs: dict, verify_enabled: bool) -> str:
    how = ("Call verify_path with path_ref set to the opponent's planner_result_ref to get verified metrics, then cite the verify result's id."
           if verify_enabled else "Use get_result on the opponent's planner result and quote numbers from it.")
    return (f"STAGE: CRITIQUE (you are the {me} agent)\nYOUR PROPOSAL:\n{json.dumps(mine)}\n\nOPPONENT PROPOSAL (critique this one):\n{json.dumps(theirs)}\n\n"
            f"{how} Then give your critique.")


def rebut_user(me: str, critique: dict, gate: dict | None) -> str:
    rows = []
    for i, c in enumerate(critique["claims"]):
        status = gate["claims"][i]["status"] if gate else "unknown"
        rows.append({"index": i, "text": c["text"], "metric": c["metric"], "value": c["value"], "tool_result_ref": c["tool_result_ref"], "evidence": status})
    return (f"STAGE: REBUTTAL (you are the {me} agent)\nThe opponent criticised your proposal. Claims (evidence = verified / unverified / unchecked):\n"
            f"{json.dumps(rows, indent=1)}\n\nGive your rebuttal.")


def revise_user(me: str, mine: dict, reason: str) -> str:
    return (f"STAGE: REVISE (you are the {me} agent)\nYOUR CURRENT PROPOSAL:\n{json.dumps(mine)}\n\nWHY YOU ARE REVISING:\n{reason}\n\n"
            "Produce an improved proposal with the tools. A compromise route is welcome if it fixes the problem without giving up your goal.")


JUDGE_SYSTEM = """You are the Judge in a debate between an Efficiency Agent and a Safety Agent about a robot path on a grid.

RULES
- Invalid paths were already disqualified by code. Judge only the candidates you are given.
- Only VERIFIED numbers count. "ignored_unverified_claims" (if any) carry no weight and must not influence your scores.
- Score BOTH agents from 0 to 10 on EVERY rubric criterion, then pick the winner by the rubric's decision rule.
- Every number you use in your rationale must also be listed in quoted_numbers as {"label": ..., "field": <field name in the verified metrics>, "value": <number>, "tool_result_ref": <that candidate's verify_result_ref, or its planner_result_ref for planner fields>}. Numbers that do not match the stored results are rejected and you will be asked to redo your answer.

FINAL REPLY FORMAT (JSON):
{"winner": "efficiency" | "safety", "chosen_verify_ref": "<the winner's verify_result_ref>",
 "scores": {"efficiency": {<criterion>: <0-10>, ...}, "safety": {<criterion>: <0-10>, ...}},
 "rationale": "<a few sentences>", "quoted_numbers": [{"label": ..., "field": ..., "value": ..., "tool_result_ref": ...}]}
"""

JUDGE_MARKER = "CANDIDATES (JSON):"


def judge_user(payload: dict) -> str:
    return f"{JUDGE_MARKER}\n{json.dumps(payload, indent=1)}\n\nDecide."
