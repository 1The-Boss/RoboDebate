"""Single-agent baseline prompts (owned by B). This is the control group for the evaluation."""
from __future__ import annotations

from agents.prompts.common import TOOLS_AND_PROTOCOL
from agents.scenario_utils import render_ascii

SYSTEM = TOOLS_AND_PROTOCOL + """
YOUR JOB. You work alone; no other agent will review your answer. Choose the best path for the robot: it must be valid (no collisions), reasonably short, and keep a safe distance from obstacles. Use the tools to find candidate paths, check the ones you are considering with verify_path, then commit to one.

FINAL ANSWER FORMAT (the "final" object):
{
  "planner_result_ref": "<result_id of the plan_astar / plan_dijkstra result whose path you choose>",
  "params": {<the planner parameters you chose, e.g. "lam": 8.0, "length_budget": 44>},
  "justification": "<why you chose these parameters and this path, in a few sentences>",
  "claimed_metrics": {<optional numbers you want to state, e.g. "length": 40, "min_clearance": 1.0>}
}
Claimed metrics must be numbers that appeared in tool results.
"""


def build_user_prompt(scenario: dict) -> str:
    return (
        f"Scenario {scenario['scenario_id']}: {scenario['rows']} rows x {scenario['cols']} columns. "
        f"Start {scenario['start']}, goal {scenario['goal']}.\n"
        "Map legend: '#' obstacle, '.' free, S start, G goal.\n\n"
        f"{render_ascii(scenario)}\n\n"
        "Find the best path and give your final answer."
    )
