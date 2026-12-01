"""Generic tool-using agent loop (owned by B). Reused by every agent (baseline, efficiency, safety).

The LLM replies with AgentStep JSON each turn: call a tool, or finish. The loop
  * forces `scenario_id` into every tool call (the agent cannot target another scenario),
  * lets the agent refer to paths by result id (`path_ref`) so it never types coordinates,
  * hides raw path lists from the model (long, and the agent should not edit them),
  * counts agent tool calls, logs every step, and enforces a step budget.

Pass `counters={"tool_calls": 0}` to read the tool-call count even when the loop raises.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from agents.logging_utils import RunLogger
from agents.messages import AgentStepSchema

# agent-facing ref argument -> real tool argument
PATH_REFS = {
    "verify_path": {"path_ref": "path"},
    "compare_paths": {"path_a_ref": "path_a", "path_b_ref": "path_b"},
}
MAX_RESULT_CHARS = 3500


class AgentLoopError(RuntimeError):
    """The agent ran out of steps without giving a valid final answer."""


@dataclass
class LoopResult:
    final: Any
    steps: int
    tool_calls: int
    messages: list = field(default_factory=list)


def _error(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


def summarize_for_llm(result: dict) -> str:
    """JSON text of a tool result with the raw path replaced by a short note."""
    shown = dict(result)
    if isinstance(shown.get("path"), list):
        ref = shown.get("result_id", "<this result>")
        shown["path"] = f"<{len(shown['path'])} cells; refer to it as path_ref='{ref}'>"
    text = json.dumps(shown)
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + " ...[truncated]"


def _resolve_args(tool: str, args: dict, scenario_id: str, tools) -> tuple[Optional[dict], Optional[dict]]:
    """Return (args, None) ready to send, or (None, error_dict)."""
    args = dict(args)
    for ref_key, real_key in PATH_REFS.get(tool, {}).items():
        if ref_key in args:
            ref = args.pop(ref_key)
            res = tools.call("get_result", {"result_id": ref})
            if "error" in res or not isinstance(res.get("path"), list):
                return None, _error("INVALID_ARGUMENT", f"{ref_key}={ref!r} is not the result_id of a planner result that has a path.")
            args[real_key] = res["path"]
    if tool == "get_result":
        args.pop("scenario_id", None)
    else:
        args["scenario_id"] = scenario_id
    return args, None


def run_tool_agent(
    *,
    llm,
    tools,
    scenario_id: str,
    system: str,
    user: str,
    final_parser: Callable[[Any], Any],
    allowed_tools: Iterable[str],
    max_steps: int = 6,
    logger: Optional[RunLogger] = None,
    node: str = "agent",
    counters: Optional[dict] = None,
) -> LoopResult:
    allowed = set(allowed_tools)
    log = logger or RunLogger("unlogged", enabled=False)
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    tool_calls = 0
    counters = counters if counters is not None else {}
    counters["tool_calls"] = 0

    for step in range(1, max_steps + 1):
        steps_left = max_steps - step
        parsed = llm.chat_json(messages, AgentStepSchema, tag=f"{node}:step{step}")
        log.event(node, "message", {"step": step, **parsed.as_dict()})
        assistant = {"role": "assistant", "content": json.dumps(parsed.as_dict())}
        nudge = " This was your last chance to call a tool: your next reply MUST be a finish." if steps_left <= 1 else ""

        if parsed.action == "call_tool":
            tool_calls += 1
            counters["tool_calls"] = tool_calls
            if parsed.tool not in allowed:
                result = _error("TOOL_NOT_ALLOWED", f"Tool {parsed.tool!r} is not available. Use one of: {', '.join(sorted(allowed))}.")
                log.event(node, "tool_call", {"tool": parsed.tool, "args": parsed.args, "rejected": True})
            else:
                args, err = _resolve_args(parsed.tool, parsed.args, scenario_id, tools)
                log.event(node, "tool_call", {"tool": parsed.tool, "args": parsed.args})
                result = err if err else tools.call(parsed.tool, args)
            log.event(node, "tool_result", {"tool": parsed.tool, "result": result})
            messages += [assistant, {"role": "user", "content": f"TOOL RESULT for {parsed.tool}:\n{summarize_for_llm(result)}\nSteps left: {steps_left}.{nudge}"}]
            continue

        try:
            final = final_parser(parsed.final)
        except ValueError as exc:
            log.event(node, "error", {"step": step, "invalid_final": str(exc)})
            messages += [assistant, {"role": "user", "content": f"Your final answer was invalid: {exc}\nFix it and reply again. Steps left: {steps_left}.{nudge}"}]
            continue
        return LoopResult(final, step, tool_calls, messages)

    raise AgentLoopError(f"no valid final answer within {max_steps} steps")
