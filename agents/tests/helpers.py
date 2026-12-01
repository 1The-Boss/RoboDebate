"""Test doubles shared by the agent tests."""
from __future__ import annotations

import json
from typing import Any

from agents.config import Config
from agents.llm import ChatResponse, LLMOutputError, TransientLLMError


class ScriptedLLM:
    """Stands in for LLMClient inside the tool loop: replays dict replies, counts calls."""

    def __init__(self, replies: list[dict]) -> None:
        self.replies = list(replies)
        self.calls = 0
        self.seen: list[list[dict]] = []

    @property
    def stats(self) -> dict:
        return {"calls": self.calls, "cache_hits": 0, "real_requests": self.calls}

    def chat_json(self, messages, schema, tag=""):
        self.calls += 1
        self.seen.append([dict(m) for m in messages])
        if not self.replies:
            raise AssertionError("ScriptedLLM ran out of replies")
        return schema.model_validate(self.replies.pop(0))


class ScriptedTransport:
    """Stands in for the HTTP layer under LLMClient: replays raw text (or raises) per request."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []

    def chat(self, messages, *, json_mode, schema_name, schema, temperature, max_tokens) -> ChatResponse:
        self.requests.append({"messages": [dict(m) for m in messages], "json_mode": json_mode, "schema_name": schema_name})
        if not self.replies:
            raise AssertionError("ScriptedTransport ran out of replies")
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return ChatResponse(item if isinstance(item, str) else json.dumps(item), prompt_tokens=10, completion_tokens=5)


class FakeSchema:
    """Duck-typed schema: requires an integer 'n'."""

    __name__ = "FakeSchema"

    @staticmethod
    def model_validate(data):
        if not isinstance(data, dict) or not isinstance(data.get("n"), int):
            raise ValueError("'n' must be an integer")
        return data["n"]

    @staticmethod
    def model_json_schema():
        return {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


def make_config(**overrides) -> Config:
    base = dict(api_key="test-key", retry_backoff_s=0.0, min_interval_s=0.0)
    base.update(overrides)
    return Config(**base)


def call(tool: str, args: dict | None = None, reasoning: str = "step") -> dict:
    return {"reasoning": reasoning, "action": "call_tool", "tool": tool, "args": args or {}}


def finish(final: dict, reasoning: str = "done") -> dict:
    return {"reasoning": reasoning, "action": "finish", "final": final}


def good_final(ref: str, **over) -> dict:
    d = {"planner_result_ref": ref, "params": {"lam": 16.0}, "justification": "Larger lambda keeps the path off the walls.",
         "claimed_metrics": {"length": 40}}
    d.update(over)
    return d


class DebateFakeLLM:
    """Deterministic stage-aware LLM double for debate graph tests."""

    def __init__(
        self,
        *,
        critique_fabricates: bool = False,
        will_revise: dict[str, bool] | None = None,
        safety_lam: float = 16.0,
        safety_lam_revise: float = 0.0,
        fail: dict[str, int] | None = None,
        judge_mode: str = "normal",
    ) -> None:
        self.calls = 0
        self.tags: list[str] = []
        self.judge_prompts: list[str] = []
        self.critique_fabricates = critique_fabricates
        self.will_revise = dict(will_revise or {})
        self.safety_lam = safety_lam
        self.safety_lam_revise = safety_lam_revise
        self.fail = dict(fail or {})
        self.judge_mode = judge_mode
        self._judge_calls = 0

    @property
    def stats(self) -> dict:
        return {"calls": self.calls, "cache_hits": 0, "real_requests": self.calls}

    @staticmethod
    def _last_tool_result(messages: list[dict]) -> dict:
        for message in reversed(messages):
            content = message.get("content", "")
            if message.get("role") == "user" and content.startswith("TOOL RESULT for "):
                payload = content.split("\n", 1)[1].split("\nSteps left:", 1)[0]
                return json.loads(payload)
        raise AssertionError("expected a tool result in the conversation")

    @staticmethod
    def _finish(final: dict, reasoning: str = "The tool result supports this answer.") -> dict:
        return {"reasoning": reasoning, "action": "finish", "final": final}

    def _agent_step(self, messages: list[dict], tag: str) -> dict:
        stage, agent, step = tag.rsplit(":", 2)
        step_number = int(step.removeprefix("step"))
        user = messages[1]["content"]
        system = messages[0]["content"]

        if stage in ("propose", "revise"):
            if step_number == 1:
                if agent == "efficiency":
                    tool, args = "plan_astar", {"heuristic_weight": 1.0}
                else:
                    import re

                    budget_match = re.search(r"LENGTH BUDGET of (\d+) moves", system)
                    args = {
                        "lam": self.safety_lam_revise if stage == "revise" else self.safety_lam,
                        "length_budget": int(budget_match.group(1)) if budget_match else None,
                    }
                    tool = "plan_dijkstra"
                return {"reasoning": "I will compare a planner result against the scenario objective.",
                        "action": "call_tool", "tool": tool, "args": args}
            result = self._last_tool_result(messages)
            return self._finish({
                "planner_result_ref": result["result_id"],
                "params": result["params"],
                "justification": "The selected planner result is grounded in the tool output.",
                "claimed_metrics": {"length": result["length"]},
            })

        if stage == "critique":
            if step_number == 1:
                marker = "OPPONENT PROPOSAL (critique this one):\n"
                opponent = json.loads(user.split(marker, 1)[1].split("\n\n", 1)[0])
                if "verify_path and compare_paths are NOT available" in system:
                    tool, args = "get_result", {"result_id": opponent["planner_result_ref"]}
                else:
                    tool, args = "verify_path", {"path_ref": opponent["planner_result_ref"]}
                return {"reasoning": "I will inspect the opponent's recorded planner result.",
                        "action": "call_tool", "tool": tool, "args": args}
            result = self._last_tool_result(messages)
            metric = "length" if "tool" in result else "min_clearance"
            value = result[metric]
            if self.critique_fabricates:
                value = value + 5
            claims = [{
                "text": f"The opponent's {metric} is {value}.",
                "metric": metric,
                "value": value,
                "tool_result_ref": result["result_id"],
            }]
            if not self.critique_fabricates:
                claims.append({
                    "text": "The opponent's path is risky overall without a verified supporting result.",
                    "metric": None,
                    "value": None,
                    "tool_result_ref": None,
                })
            return self._finish({"claims": claims})

        if stage == "rebut":
            revise = self.will_revise.get(agent, False)
            return self._finish({
                "responses": [{
                    "claim_index": 0,
                    "stance": "concede",
                    "text": "I accept the supported part of this criticism.",
                }],
                "will_revise": revise,
                "revision_hint": "Use a shorter path while preserving clearance." if revise else None,
            })

        raise AssertionError(f"unexpected fake-agent stage: {stage}")

    def _judge_answer(self, messages: list[dict]) -> dict:
        from agents.prompts.debate import JUDGE_MARKER

        prompt = messages[1]["content"]
        self.judge_prompts.append(prompt)
        payload = json.loads(prompt.split(JUDGE_MARKER + "\n", 1)[1].split("\n\nDecide.", 1)[0])
        candidates = payload["candidates"]
        verified = "verified" in candidates["safety"]
        winner = "safety" if verified else "efficiency"
        scores = {
            agent: {criterion: score for criterion in payload["rubric"]}
            for agent, score in (("efficiency", 5), ("safety", 8))
        }
        if not verified:
            scores = {
                agent: {criterion: (8 if agent == "efficiency" else 5) for criterion in payload["rubric"]}
                for agent in ("efficiency", "safety")
            }

        if verified:
            candidate = candidates["safety"]
            field_name = "min_clearance"
            value = candidate["verified"][field_name]
        else:
            candidate = candidates["efficiency"]
            field_name = "length"
            value = candidate["planner"][field_name]
        quoted = [{
            "label": f"{winner} {field_name}",
            "field": field_name,
            "value": value,
            "tool_result_ref": candidate["cite_ref"],
        }]

        self._judge_calls += 1
        if self.judge_mode == "no_quotes":
            quoted = []
        elif self.judge_mode == "always_wrong" or (self.judge_mode == "wrong_once" and self._judge_calls == 1):
            quoted[0]["value"] = 99
        return {
            "winner": winner,
            "chosen_verify_ref": candidate["cite_ref"],
            "scores": scores,
            "rationale": "The selected path best matches the available evidence and rubric.",
            "quoted_numbers": quoted,
        }

    def chat_json(self, messages, schema, tag=""):
        self.calls += 1
        self.tags.append(tag)
        if tag.startswith("judge:"):
            answer = self._judge_answer(messages)
            return schema.model_validate(answer)

        stage_key = ":".join(tag.split(":")[:2])
        remaining_failures = self.fail.get(stage_key, 0)
        if remaining_failures:
            self.fail[stage_key] = remaining_failures - 1
            raise LLMOutputError(f"planned fake failure for {stage_key}")

        answer = self._agent_step(messages, tag)
        return schema.model_validate(answer)
