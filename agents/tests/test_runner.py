"""Needs pydantic (RunResult). Skipped without it."""
import tempfile

import pytest

pytest.importorskip("pydantic")

from agents.config import Config  # noqa: E402
from agents.runner import run_debate  # noqa: E402
from agents.tests.helpers import DebateFakeLLM, ScriptedLLM, call, finish, good_final  # noqa: E402
from agents.tool_client import InProcessToolClient  # noqa: E402
from shared.schemas import Proposal, RunCondition, RunResult  # noqa: E402

SID = "s21-20x20-d5"


def test_single_agent_run_returns_a_valid_run_result():
    with tempfile.TemporaryDirectory() as d:
        llm = ScriptedLLM([call("plan_astar"), call("plan_dijkstra", {"lam": 16, "length_budget": 45}),
                           finish(good_final("res_dijkstra_0002"))])
        tools = InProcessToolClient()
        res = run_debate(SID, "single_agent", config=Config(), llm=llm, tools=tools, log_dir=d, run_id="r1")
        assert isinstance(res, RunResult) and res.condition is RunCondition.single_agent
        assert res.error is None and res.llm_calls == 3 and res.tool_calls == 2 and res.log_path.endswith("r1.jsonl")
        assert len(res.final_path) == 41
        assert tools.call("get_result", {"result_id": res.final_verify_ref})["valid"] is True


def test_run_without_logging_does_not_create_log_directory(tmp_path):
    log_dir = tmp_path / "not-created" / "logs"
    llm = ScriptedLLM([
        call("plan_astar"),
        call("plan_dijkstra", {"lam": 16, "length_budget": 45}),
        finish(good_final("res_dijkstra_0002")),
    ])
    res = run_debate(
        SID, "single_agent", config=Config(logging_enabled=False), llm=llm,
        tools=InProcessToolClient(), log_dir=str(log_dir), run_id="no-log",
    )

    assert res.error is None and res.final_path and res.log_path == ""
    assert not log_dir.exists()


def test_proposal_dict_from_baseline_matches_the_shared_schema():
    from agents.baseline import run_single_agent

    out = run_single_agent(SID, ScriptedLLM([call("plan_astar"), finish(good_final("res_astar_0001"))]), InProcessToolClient())
    Proposal.model_validate(out.proposal)


def test_debate_conditions_return_contract_results():
    for cond, expected_winner in (("robodebate", "safety"), (RunCondition.debate_no_verify, "efficiency")):
        with tempfile.TemporaryDirectory() as d:
            llm = DebateFakeLLM()
            res = run_debate(SID, cond, config=Config(), llm=llm, tools=InProcessToolClient(), log_dir=d)
        assert isinstance(res, RunResult) and res.condition.value == cond
        assert res.error is None and res.winner == expected_winner
        assert res.llm_calls == llm.calls and res.llm_calls > 0
        assert res.final_path and res.log_path.endswith(".jsonl")


def test_unknown_condition_rejected():
    with pytest.raises(ValueError):
        run_debate(SID, "nonsense", config=Config(), llm=ScriptedLLM([]), tools=InProcessToolClient())
