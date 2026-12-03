"""Run one baseline or debate condition and return the shared Pydantic RunResult."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional, Union

from agents.baseline import run_single_agent
from agents.config import Config, load_config
from agents.llm import DiskCache, LLMClient
from agents.logging_utils import RunLogger
from agents.tool_client import ToolClient, make_tool_client
from shared.schemas import RunCondition, RunResult


def build_llm(config: Config) -> LLMClient:
    cache = DiskCache(config.cache_dir) if config.cache_dir else None
    return LLMClient(config, cache=cache)


def new_run_id(condition: str, scenario_id: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{condition}-{scenario_id}-{stamp}-{uuid.uuid4().hex[:6]}"


def run_debate(
    scenario_id: str,
    condition: Union[RunCondition, str],
    *,
    config: Optional[Config] = None,
    llm: Optional[LLMClient] = None,
    tools: Optional[ToolClient] = None,
    run_id: Optional[str] = None,
    log_dir: Optional[str] = None,
    max_steps: int = 6,
) -> RunResult:
    """Run one scenario under one condition and return the contract's RunResult.

    Pass `llm` / `tools` to reuse them across many runs (the evaluation harness should: starting
    an MCP server per run is slow). Whatever you pass in is NOT closed here.
    """
    cond = RunCondition(condition)
    config = config or load_config()
    own_tools = tools is None
    tools = tools or make_tool_client(config.tool_backend)
    try:
        llm = llm or build_llm(config)
        run_id = run_id or new_run_id(cond.value, scenario_id)
        logger = RunLogger(run_id, log_dir or config.log_dir, enabled=config.logging_enabled)
        if cond is RunCondition.single_agent:
            outcome = run_single_agent(scenario_id, llm, tools, logger, max_steps=max_steps)
        else:
            from agents.debate import run_debate_condition

            outcome = run_debate_condition(
                scenario_id,
                cond.value,
                llm,
                tools,
                logger,
                max_steps={stage: max_steps for stage in ("propose", "critique", "rebut", "revise")},
                run_id=run_id,
            )
    finally:
        if own_tools:
            tools.close()

    return RunResult(
        run_id=run_id, scenario_id=scenario_id, condition=cond,
        final_path=outcome.final_path, final_verify_ref=outcome.final_verify_ref, winner=outcome.winner,
        llm_calls=outcome.llm_calls, tool_calls=outcome.tool_calls, log_path=logger.log_path, error=outcome.error,
    )
