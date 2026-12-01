import os
import tempfile

from agents.baseline import run_single_agent
from agents.logging_utils import RunLogger, read_log
from agents.tests.helpers import ScriptedLLM, call, finish, good_final
from agents.tool_client import InProcessToolClient, StubToolClient

SID = "s21-20x20-d5"


def _script_ok():
    return [
        call("plan_astar"),
        call("plan_dijkstra", {"lam": 16, "length_budget": 45}),
        call("verify_path", {"path_ref": "res_dijkstra_0002"}),
        finish(good_final("res_dijkstra_0002")),
    ]


def test_success_path_copies_path_from_the_tool():
    t = InProcessToolClient()
    llm = ScriptedLLM(_script_ok())
    out = run_single_agent(SID, llm, t)
    assert out.error is None and out.condition == "single_agent"
    planner = t.call("get_result", {"result_id": "res_dijkstra_0002"})
    assert out.final_path == planner["path"] and out.planner_result_ref == "res_dijkstra_0002"
    final = t.call("get_result", {"result_id": out.final_verify_ref})
    assert final["valid"] is True and final["length"] == 40
    assert out.llm_calls == 4 and out.tool_calls == 3  # the runner's own verify call is not counted
    p = out.proposal
    assert p["agent"] == "single" and p["round"] == 0 and p["verify_result_ref"] == out.final_verify_ref
    assert p["params"] == planner["params"]  # tool's truth, not the agent's claim
    assert p["claimed_metrics"] == {"length": 40}


def test_agent_cannot_invent_a_path():
    t = InProcessToolClient()
    sneaky = good_final("res_astar_0001", path=[[0, 0], [19, 19]])  # extra field is ignored
    out = run_single_agent(SID, ScriptedLLM([call("plan_astar"), finish(sneaky)]), t)
    assert out.error is None and out.final_path == t.call("get_result", {"result_id": "res_astar_0001"})["path"]
    assert [19, 19] != out.final_path[1]


def test_citing_a_nonexistent_result_is_an_error_and_verifies_as_invalid():
    t = InProcessToolClient()
    out = run_single_agent(SID, ScriptedLLM([call("plan_astar"), finish(good_final("res_astar_0777"))]), t)
    assert "does not exist" in out.error and out.final_path == []
    v = t.call("get_result", {"result_id": out.final_verify_ref})
    assert v["valid"] is False  # empty path is verified as invalid, so evaluation counts it as a failure


def test_citing_a_non_planner_result_is_an_error():
    t = InProcessToolClient()
    llm = ScriptedLLM([call("plan_astar"), call("verify_path", {"path_ref": "res_astar_0001"}), finish(good_final("res_astar_0001"))])
    ok = run_single_agent(SID, llm, t)
    assert ok.error is None
    # a verify result id cannot even pass the draft parser (must be astar/dijkstra), so the agent is told to fix it
    llm2 = ScriptedLLM([call("plan_astar"), finish(good_final("res_verify_0002")), finish(good_final("res_astar_0001"))])
    out = run_single_agent(SID, llm2, InProcessToolClient())
    assert out.error is None and out.llm_calls == 3


def test_planner_result_that_found_no_path_is_an_error():
    t = InProcessToolClient()
    t.call("get_scenario", {"seed": 21})
    # forge a not-found planner result directly in the store
    stored = t.store.put("astar", {"tool": "plan_astar", "scenario_id": SID, "params": {}, "found": False, "path": [],
                                   "length": 0, "cost": 0.0, "nodes_expanded": 1, "within_budget": None})
    out = run_single_agent(SID, ScriptedLLM([finish(good_final(stored["result_id"]))]), t)
    assert "found no path" in out.error and out.final_path == []


def test_running_out_of_steps_is_recorded_not_raised():
    t = InProcessToolClient()
    out = run_single_agent(SID, ScriptedLLM([call("plan_astar")] * 3), t, max_steps=3)
    assert "AgentLoopError" in out.error and out.final_path == [] and out.llm_calls == 3 and out.tool_calls == 3
    assert t.call("get_result", {"result_id": out.final_verify_ref})["valid"] is False


def test_llm_output_failure_is_recorded_not_raised():
    from agents.llm import LLMOutputError

    class Broken(ScriptedLLM):
        def chat_json(self, messages, schema, tag=""):
            self.calls += 1
            raise LLMOutputError("model keeps returning prose")

    out = run_single_agent(SID, Broken([]), InProcessToolClient())
    assert "LLMOutputError" in out.error and out.final_path == [] and out.final_verify_ref


def test_logs_a_verdict_event():
    with tempfile.TemporaryDirectory() as d:
        log = RunLogger("b1", d)
        run_single_agent(SID, ScriptedLLM(_script_ok()), InProcessToolClient(), log)
        rows = read_log(log.log_path)
        assert rows[-1]["kind"] == "verdict" and rows[-1]["payload"]["llm_calls"] == 4
        assert {"message", "tool_call", "tool_result", "verdict"} <= {r["kind"] for r in rows}


def test_prompt_contains_map_and_protocol():
    llm = ScriptedLLM([call("plan_astar"), finish(good_final("res_astar_0001"))])
    run_single_agent(SID, llm, InProcessToolClient())
    system, user = llm.seen[0][0]["content"], llm.seen[0][1]["content"]
    assert "plan_dijkstra" in system and "FINAL ANSWER FORMAT" in system and "never type path coordinates" in system
    assert "s21-20x20-d5" in user and "S" in user and "G" in user and user.count("\n") > 20


def test_works_against_the_stub_backend():
    t = StubToolClient()
    llm = ScriptedLLM([call("plan_dijkstra", {"lam": 8}), finish(good_final("res_dijkstra_0001"))])
    out = run_single_agent(SID, llm, t)
    assert out.error is None and len(out.final_path) == 41
    assert t.call("get_result", {"result_id": out.final_verify_ref})["valid"] is True
