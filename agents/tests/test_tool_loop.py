import os
import tempfile

from agents.logging_utils import RunLogger, read_log
from agents.messages import parse_proposal_draft
from agents.tests.helpers import ScriptedLLM, call, finish, good_final
from agents.tool_client import InProcessToolClient
from agents.tool_loop import AgentLoopError, run_tool_agent, summarize_for_llm

SID = "s21-20x20-d5"
ALLOWED = ("plan_astar", "plan_dijkstra", "verify_path", "compare_paths", "get_result")


def _setup():
    t = InProcessToolClient()
    t.call("get_scenario", {"seed": 21})
    return t


def _run(llm, tools, **kw):
    return run_tool_agent(llm=llm, tools=tools, scenario_id=SID, system="SYS", user="USER",
                          final_parser=parse_proposal_draft, allowed_tools=ALLOWED, **kw)


def test_full_loop_with_path_refs():
    t = _setup()
    llm = ScriptedLLM([
        call("plan_astar"),
        call("plan_dijkstra", {"lam": 16, "length_budget": 45}),
        call("compare_paths", {"path_a_ref": "res_astar_0001", "path_b_ref": "res_dijkstra_0002"}),
        finish(good_final("res_dijkstra_0002")),
    ])
    res = _run(llm, t)
    assert res.final.planner_result_ref == "res_dijkstra_0002"
    assert res.steps == 4 and res.tool_calls == 3 and llm.calls == 4
    cmp_msg = llm.seen[3][-1]["content"]  # the compare result the model saw
    assert "TOOL RESULT for compare_paths" in cmp_msg and '"safer": "b"' in cmp_msg


def test_scenario_id_is_forced():
    t = _setup()
    llm = ScriptedLLM([call("plan_astar", {"scenario_id": "s999-1x1-d0"}), finish(good_final("res_astar_0001"))])
    _run(llm, t)
    assert t.call("get_result", {"result_id": "res_astar_0001"})["scenario_id"] == SID


def test_get_result_does_not_receive_a_scenario_id():
    t = _setup()
    llm = ScriptedLLM([
        call("plan_astar"),
        call("get_result", {"result_id": "res_astar_0001"}),
        finish(good_final("res_astar_0001")),
    ])
    _run(llm, t)
    assert '"result_id": "res_astar_0001"' in llm.seen[2][-1]["content"]
    assert "Bad arguments for get_result" not in llm.seen[2][-1]["content"]


def test_model_never_sees_raw_paths():
    t = _setup()
    llm = ScriptedLLM([call("plan_astar"), finish(good_final("res_astar_0001"))])
    _run(llm, t)
    shown = llm.seen[1][-1]["content"]
    assert "[[0, 0]" not in shown and "refer to it as path_ref='res_astar_0001'" in shown


def test_disallowed_tool_is_reported_and_counted():
    t = _setup()
    llm = ScriptedLLM([call("get_scenario", {"seed": 5}), call("plan_astar"), finish(good_final("res_astar_0001"))])
    res = _run(llm, t)
    assert "TOOL_NOT_ALLOWED" in llm.seen[1][-1]["content"] and res.tool_calls == 2


def test_bad_path_ref_becomes_error_message():
    t = _setup()
    llm = ScriptedLLM([call("verify_path", {"path_ref": "res_astar_0042"}), call("plan_astar"), finish(good_final("res_astar_0001"))])
    _run(llm, t)
    assert "INVALID_ARGUMENT" in llm.seen[1][-1]["content"]


def test_tool_errors_are_fed_back_not_raised():
    t = _setup()
    llm = ScriptedLLM([call("plan_dijkstra", {"lam": -5}), call("plan_dijkstra", {"lam": 8}), finish(good_final("res_dijkstra_0001"))])
    res = _run(llm, t)
    assert "lam must be >= 0" in llm.seen[1][-1]["content"] and res.final.planner_result_ref == "res_dijkstra_0001"


def test_invalid_final_is_retried():
    t = _setup()
    llm = ScriptedLLM([
        call("plan_astar"),
        finish({"planner_result_ref": "nonsense", "justification": "short"}),
        finish(good_final("res_astar_0001")),
    ])
    res = _run(llm, t)
    assert res.steps == 3 and "final answer was invalid" in llm.seen[2][-1]["content"]


def test_runs_out_of_steps():
    t = _setup()
    llm = ScriptedLLM([call("plan_astar")] * 3)
    try:
        _run(llm, t, max_steps=3)
    except AgentLoopError as exc:
        assert "3 steps" in str(exc)
    else:
        raise AssertionError("expected AgentLoopError")
    assert llm.calls == 3


def test_last_chance_nudge():
    t = _setup()
    llm = ScriptedLLM([call("plan_astar"), call("plan_astar"), finish(good_final("res_astar_0001"))])
    _run(llm, t, max_steps=3)
    assert "MUST be a finish" not in llm.seen[1][-1]["content"]  # 2 steps left: no nudge yet
    assert "Steps left: 1" in llm.seen[2][-1]["content"] and "MUST be a finish" in llm.seen[2][-1]["content"]


def test_counters_survive_a_failed_loop():
    t = _setup()
    counters = {}
    try:
        _run(ScriptedLLM([call("plan_astar")] * 2), t, max_steps=2, counters=counters)
    except AgentLoopError:
        pass
    assert counters["tool_calls"] == 2


def test_logging_of_steps_calls_and_results():
    t = _setup()
    with tempfile.TemporaryDirectory() as d:
        log = RunLogger("loop-test", d)
        _run(ScriptedLLM([call("plan_astar"), finish(good_final("res_astar_0001"))]), t, logger=log, node="n1")
        kinds = [r["kind"] for r in read_log(log.log_path)]
        assert kinds == ["message", "tool_call", "tool_result", "message"]
        assert all(r["node"] == "n1" for r in read_log(log.log_path))


def test_summarize_for_llm():
    s = summarize_for_llm({"result_id": "res_astar_0001", "path": [[0, 0]] * 40, "length": 39})
    assert "40 cells" in s and "[[0, 0]" not in s
    assert summarize_for_llm({"result_id": "x", "blob": "a" * 10000}).endswith("...[truncated]")
