"""Agent-side message schemas for Day 1 (owned by B). Deliberately pydantic-free.

They follow the same duck-typing the LLM wrapper uses for any schema:
`.model_validate(data)` (raises ValueError if bad) and `.model_json_schema()`.
Shared contracts (Proposal, Critique, ...) stay in shared/schemas.py; these are
the *internal* shapes the tool loop needs.

AgentStep   : one turn of an agent  (call a tool, or finish)
ProposalDraft: the agent's final answer. NO path in it on purpose: the path always
               comes from the cited planner result, so an agent cannot invent one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from shared.constants import RESULT_ID_PATTERN, is_result_id

ACTIONS = ("call_tool", "finish")


@dataclass
class AgentStep:
    reasoning: str
    action: str
    tool: Optional[str] = None
    args: dict = field(default_factory=dict)
    final: Optional[dict] = None

    def as_dict(self) -> dict:
        d: dict[str, Any] = {"reasoning": self.reasoning, "action": self.action}
        if self.action == "call_tool":
            d.update(tool=self.tool, args=self.args)
        else:
            d["final"] = self.final
        return d


class AgentStepSchema:
    """Duck-typed schema object for LLMClient.chat_json."""

    __name__ = "AgentStep"

    @staticmethod
    def model_validate(data: Any) -> AgentStep:
        if not isinstance(data, dict):
            raise ValueError(f"reply must be a JSON object, got {type(data).__name__}")
        action = data.get("action")
        if action not in ACTIONS:
            raise ValueError(f"'action' must be one of {ACTIONS}, got {action!r}")
        reasoning = data.get("reasoning", "")
        if not isinstance(reasoning, str):
            raise ValueError("'reasoning' must be a string")
        if action == "call_tool":
            tool, args = data.get("tool"), data.get("args", {})
            if not isinstance(tool, str) or not tool:
                raise ValueError("'tool' (string) is required when action is 'call_tool'")
            if args is None:
                args = {}
            if not isinstance(args, dict):
                raise ValueError("'args' must be a JSON object")
            return AgentStep(reasoning, action, tool=tool, args=args)
        final = data.get("final")
        if not isinstance(final, dict):
            raise ValueError("'final' (JSON object) is required when action is 'finish'")
        return AgentStep(reasoning, action, final=final)

    @staticmethod
    def model_json_schema() -> dict:
        return {
            "title": "AgentStep",
            "type": "object",
            "required": ["reasoning", "action"],
            "properties": {
                "reasoning": {"type": "string", "description": "brief: why this step"},
                "action": {"enum": list(ACTIONS)},
                "tool": {"type": "string", "description": "tool name, when action is call_tool"},
                "args": {"type": "object", "description": "tool arguments, when action is call_tool"},
                "final": {"type": "object", "description": "your final answer, when action is finish"},
            },
        }


@dataclass
class ProposalDraft:
    planner_result_ref: str
    params: dict
    justification: str
    claimed_metrics: dict = field(default_factory=dict)


def parse_proposal_draft(data: Any) -> ProposalDraft:
    """Validate an agent's final answer. Raises ValueError with a message the agent can act on."""
    if not isinstance(data, dict):
        raise ValueError("final answer must be a JSON object")
    ref = data.get("planner_result_ref")
    if not is_result_id(ref) or not ref.startswith(("res_astar_", "res_dijkstra_", "res_fw_", "res_prm_", "res_rrt_")):
        raise ValueError(
            "'planner_result_ref' must be the result_id of a planner result (plan_astar, plan_dijkstra, plan_floyd_warshall, plan_prm or plan_rrt) "
            f"(like 'res_astar_0001' or 'res_rrt_0002'), got {ref!r}"
        )
    params = data.get("params", {})
    if not isinstance(params, dict) or any(
        v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))) for v in params.values()
    ):
        raise ValueError("'params' must be a JSON object whose values are numbers or null")
    justification = data.get("justification")
    if not isinstance(justification, str) or len(justification.strip()) < 10:
        raise ValueError("'justification' must be a string of at least 10 characters explaining your parameter choices")
    claimed = data.get("claimed_metrics", {}) or {}
    if not isinstance(claimed, dict) or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) for v in claimed.values()
    ):
        raise ValueError("'claimed_metrics' must be a JSON object whose values are numbers")
    return ProposalDraft(ref, {k: v for k, v in params.items()}, justification.strip(), dict(claimed))


CLAIM_METRICS = (
    "length", "optimal_length", "length_ratio_vs_optimal", "weighted_cost",
    "min_clearance", "mean_clearance", "cells_below_margin", "nodes_expanded",
)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_claims(data: Any) -> list[dict]:
    if not isinstance(data, dict):
        raise ValueError("critique must be a JSON object")
    claims = data.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("'claims' must be a non-empty list")
    parsed = []
    for claim in claims[:4]:
        if not isinstance(claim, dict):
            raise ValueError("each claim must be a JSON object")
        text = claim.get("text")
        if not isinstance(text, str) or len(text.strip()) < 5:
            raise ValueError("claim text must be a string of at least 5 characters")
        metric = claim.get("metric")
        if metric is not None and metric not in CLAIM_METRICS:
            raise ValueError(f"metric must be one of {CLAIM_METRICS}, or null")
        value = claim.get("value")
        if value is not None and not _number(value):
            raise ValueError("claim value must be a number or null")
        ref = claim.get("tool_result_ref")
        if not is_result_id(ref):
            ref = None
        parsed.append({
            "text": text.strip(),
            "metric": metric,
            "value": float(value) if value is not None else None,
            "tool_result_ref": ref,
        })
    return parsed


class CritiqueSchema:
    __name__ = "Critique"

    @staticmethod
    def model_validate(data: Any) -> dict:
        return {"claims": parse_claims(data)}

    @staticmethod
    def model_json_schema() -> dict:
        return {
            "title": "Critique",
            "type": "object",
            "required": ["claims"],
            "properties": {
                "claims": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 4,
                    "items": {
                        "type": "object",
                        "required": ["text"],
                        "properties": {
                            "text": {"type": "string", "minLength": 5},
                            "metric": {"anyOf": [{"type": "string", "enum": list(CLAIM_METRICS)}, {"type": "null"}]},
                            "value": {"type": ["number", "null"]},
                            "tool_result_ref": {"type": ["string", "null"], "pattern": RESULT_ID_PATTERN},
                        },
                        "additionalProperties": False,
                    },
                },
            },
            "additionalProperties": False,
        }


def make_rebuttal_parser(claim_count: int):
    def parse(data: Any) -> dict:
        if not isinstance(data, dict):
            raise ValueError("rebuttal must be a JSON object")
        responses = data.get("responses")
        if not isinstance(responses, list) or not responses:
            raise ValueError("'responses' must be a non-empty list")
        parsed_responses = []
        for response in responses:
            if not isinstance(response, dict):
                raise ValueError("each rebuttal response must be a JSON object")
            index = response.get("claim_index")
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < claim_count:
                raise ValueError(f"claim_index must be an integer from 0 to {claim_count - 1}")
            stance = response.get("stance")
            if stance not in ("concede", "partially_concede", "dispute"):
                raise ValueError("stance must be concede, partially_concede, or dispute")
            text = response.get("text")
            if not isinstance(text, str) or len(text.strip()) < 5:
                raise ValueError("response text must be a string of at least 5 characters")
            ref = response.get("tool_result_ref")
            if ref is not None and not is_result_id(ref):
                raise ValueError("tool_result_ref must be a valid result id or null")
            parsed_responses.append({
                "claim_index": index,
                "stance": stance,
                "text": text.strip(),
                "tool_result_ref": ref,
            })
        will_revise = data.get("will_revise", False)
        if not isinstance(will_revise, bool):
            raise ValueError("'will_revise' must be a boolean")
        hint = data.get("revision_hint")
        if hint is not None and not isinstance(hint, str):
            raise ValueError("'revision_hint' must be a string or null")
        return {
            "responses": parsed_responses,
            "will_revise": will_revise,
            "revision_hint": hint.strip() if isinstance(hint, str) else None,
        }

    return parse


def make_judge_schema(criteria: list[str], refs: dict[str, str]):
    agents = ("efficiency", "safety")
    ref_pattern = RESULT_ID_PATTERN
    allowed_refs = set(refs.values())

    class JudgeSchema:
        __name__ = "JudgeVerdict"
        schema_name = "JudgeVerdict"

        @staticmethod
        def model_validate(data: Any) -> dict:
            if not isinstance(data, dict):
                raise ValueError("judge verdict must be a JSON object")
            winner = data.get("winner")
            if winner not in agents:
                raise ValueError("'winner' must be efficiency or safety")
            chosen_ref = data.get("chosen_verify_ref") or refs.get(winner)
            if not is_result_id(chosen_ref) or chosen_ref != refs.get(winner):
                raise ValueError("'chosen_verify_ref' must match the winning candidate's result id")

            scores = data.get("scores")
            if not isinstance(scores, dict) or set(scores) != set(agents):
                raise ValueError("scores must contain exactly efficiency and safety")
            parsed_scores = {}
            for agent in agents:
                row = scores[agent]
                if not isinstance(row, dict) or set(row) != set(criteria):
                    raise ValueError(f"scores for {agent} must include every rubric criterion exactly once")
                parsed_row = {}
                for criterion in criteria:
                    value = row[criterion]
                    if not _number(value) or not 0 <= value <= 10:
                        raise ValueError(f"score {agent}.{criterion} must be a number from 0 to 10")
                    parsed_row[criterion] = float(value)
                parsed_scores[agent] = parsed_row

            rationale = data.get("rationale")
            if not isinstance(rationale, str) or len(rationale.strip()) < 20:
                raise ValueError("rationale must be a string of at least 20 characters")
            quoted = data.get("quoted_numbers", [])
            if not isinstance(quoted, list) or len(quoted) > 16:
                raise ValueError("'quoted_numbers' must be a list of at most 16 items")
            parsed_quoted = []
            for item in quoted:
                if not isinstance(item, dict):
                    raise ValueError("each quoted number must be a JSON object")
                label, field_name = item.get("label"), item.get("field")
                value, ref = item.get("value"), item.get("tool_result_ref")
                if not isinstance(label, str) or not label.strip() or not isinstance(field_name, str) or not field_name:
                    raise ValueError("quoted number label and field must be non-empty strings")
                if not _number(value):
                    raise ValueError("quoted number value must be numeric")
                if ref not in allowed_refs or not is_result_id(ref):
                    raise ValueError("quoted number must cite one of the candidate result ids")
                parsed_quoted.append({
                    "label": label.strip(),
                    "field": field_name,
                    "value": float(value),
                    "tool_result_ref": ref,
                })
            return {
                "winner": winner,
                "chosen_verify_ref": chosen_ref,
                "scores": parsed_scores,
                "rationale": rationale.strip(),
                "quoted_numbers": parsed_quoted,
            }

        @staticmethod
        def model_json_schema() -> dict:
            score_properties = {
                agent: {
                    "type": "object",
                    "properties": {criterion: {"type": "number", "minimum": 0, "maximum": 10} for criterion in criteria},
                    "required": list(criteria),
                    "additionalProperties": False,
                }
                for agent in agents
            }
            return {
                "title": "JudgeVerdict",
                "type": "object",
                "required": ["winner", "scores", "rationale", "quoted_numbers"],
                "properties": {
                    "winner": {"type": "string", "enum": list(agents)},
                    "chosen_verify_ref": {"type": ["string", "null"], "pattern": ref_pattern},
                    "scores": {
                        "type": "object",
                        "properties": score_properties,
                        "required": list(agents),
                        "additionalProperties": False,
                    },
                    "rationale": {"type": "string", "minLength": 20},
                    "quoted_numbers": {
                        "type": "array",
                        "maxItems": 16,
                        "items": {
                            "type": "object",
                            "required": ["label", "field", "value", "tool_result_ref"],
                            "properties": {
                                "label": {"type": "string"},
                                "field": {"type": "string"},
                                "value": {"type": "number"},
                                "tool_result_ref": {"type": "string", "pattern": ref_pattern, "enum": sorted(allowed_refs)},
                            },
                            "additionalProperties": False,
                        },
                    },
                },
                "additionalProperties": False,
            }

    return JudgeSchema
