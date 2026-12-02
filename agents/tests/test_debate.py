import json
import os
import tempfile

import pytest

from agents.debate import run_debate_condition
from agents.logging_utils import RunLogger, read_log
from agents.tests.helpers import DebateFakeLLM
from agents.tool_client import InProcessToolClient

SID = "s21-20x20-d5"


def _run(llm, condition="robodebate", **kw):
    tools = InProcessToolClient()
    with tempfile.TemporaryDirectory() as d:
        log = RunLogger("t", d)
        out = run_debate_condition(SID, condition, llm, tools, log, engine="walk", **kw)
        return out, tools, read_log(log.log_path)


def _events(rows, kind, node_prefix=""):
    return [r for r in rows if r["kind"] == kind and r["node"].startswith(node_prefix)]


def test_full_robodebate_happy_path():
    llm = DebateFakeLLM()
    out, tools, rows = _run(llm)
    assert out.error is None and out.winner == "safety" and out.condition == "robodebate"
    safety_planner = tools.call("get_result", {"result_id": out.planner_result_ref})
    assert safety_planner["tool"] == "plan_dijkstra" and out.final_path == safety_planner["path"]
    assert tools.call("get_result", {"result_id": out.final_verify_ref})["valid"] is True
    assert out.llm_calls == llm.calls == 11 and out.tool_calls == 4  # propose 4 + critique 4 + rebut 2 + judge 1; one tool call per tool-using loop
    assert _events(rows, "verdict", "debate")[-1]["payload"]["trace"] == ["propose", "critique", "rebut", "revise", "verify", "judge"]
    v = out.verdict
    assert v["winner"] == "safety" and v["chosen_verify_ref"].startswith("res_verify_") and v["disqualified"] == []
    assert v["quoted_numbers"] and out.state["verification_ok"] is True


def test_every_proposal_path_comes_from_a_planner_and_is_verified():
    out, tools, _ = _run(DebateFakeLLM())
    for p in out.state["proposals"][:2]:
        assert p["path"] == tools.call("get_result", {"result_id": p["planner_result_ref"]})["path"]
    final = {p["agent"]: p for p in out.state["proposals"]}
    assert all(p["verify_result_ref"] for p in final.values())


def test_gate_keeps_verified_claims_and_ignores_the_rest():
    llm = DebateFakeLLM()
    out, _, rows = _run(llm)
    gates = [r["payload"] for r in _events(rows, "gate", "critique:")]
    assert len(gates) == 2 and all(g["mode"] == "enforced" and g["evidence_status"] == "verified" for g in gates)
    assert [c["status"] for c in gates[0]["claims"]] == ["verified", "unverified"]
    payload = json.loads(llm.judge_prompts[0].split("CANDIDATES (JSON):\n", 1)[1].rsplit("\n\nDecide.", 1)[0])
    assert any("risky overall" in c["text"] for c in payload["debate"]["ignored_unverified_claims"])
    assert all("risky overall" not in c["text"] for crit in payload["debate"]["critiques"] for c in crit["claims"])


def test_fabricated_numbers_are_rejected_by_the_gate():
    llm = DebateFakeLLM(critique_fabricates=True)
    out, _, rows = _run(llm)
    gates = [r["payload"] for r in _events(rows, "gate", "critique:")]
    assert all(g["evidence_status"] == "unverified" and "says" in g["claims"][0]["reason"] for g in gates)
    assert all(c["evidence_status"] == "unverified" for c in out.state["critiques"])
    assert out.winner in ("efficiency", "safety")  # the debate still completes; fabricated claims just carry no weight


def test_agent_that_asks_to_revise_gets_a_second_proposal():
    llm = DebateFakeLLM(will_revise={"efficiency": True})
    out, _, rows = _run(llm)
    effs = [p for p in out.state["proposals"] if p["agent"] == "efficiency"]
    assert sorted({p["round"] for p in effs}) == [0, 1] and out.state["round"] == 1 and out.state["retries"] == 0
    assert llm.calls == 13 and out.llm_calls == 13  # +2 for the revise loop
    assert "revise:efficiency:step1" in llm.tags


def test_budgeted_safety_path_avoids_retry_when_it_fits():
    # At the optimal-length budget, budget-aware Dijkstra returns a feasible shortest path.
    llm = DebateFakeLLM(safety_lam=16.0, safety_lam_revise=0.0)
    out, _, rows = _run(llm, budget_ratio=1.0)
    v = _events(rows, "verdict", "debate")[-1]["payload"]
    assert v["trace"] == ["propose", "critique", "rebut", "revise", "verify", "judge"] and v["retries"] == 0
    first = out.state["verifications"][0]["agents"]["safety"]
    assert first["ok"] is True and out.state["verification_ok"] is True and out.error is None


def test_infeasible_budget_retries_are_capped_and_judge_still_decides():
    llm = DebateFakeLLM(safety_lam=16.0, safety_lam_revise=16.0)
    out, _, rows = _run(llm, budget_ratio=0.95)
    assert out.state["retries"] == 2 and out.state["verification_ok"] is False
    assert out.winner in ("efficiency", "safety") and out.error is None


def test_agent_failure_has_no_fallback_but_gets_retried():
    llm = DebateFakeLLM(fail={"propose:safety": 1})
    out, _, rows = _run(llm)
    assert any("propose:safety" in e for e in out.notes)
    first = out.state["verifications"][0]["agents"]["safety"]
    assert first == {"ok": False, "reason": "no proposal", "verify_ref": None}
    assert out.state["retries"] == 1 and out.winner is not None  # the retry produced the missing proposal
    # Efficiency did not revise, so its verified result is reused without duplicating its proposal
    eff_props = [p for p in out.state["proposals"] if p["agent"] == "efficiency"]
    assert len(eff_props) == 2
    assert out.state["verifications"][0]["agents"]["efficiency"]["verify_ref"] == out.state["verifications"][1]["agents"]["efficiency"]["verify_ref"]


def test_both_agents_failing_forever_means_no_winner_and_an_invalid_result():
    llm = DebateFakeLLM(fail={"propose:efficiency": 99, "propose:safety": 99, "revise:efficiency": 99, "revise:safety": 99})
    out, tools, _ = _run(llm)
    assert out.winner == "none"
    assert out.error.startswith("no winner") and out.final_path == []
    assert tools.call("get_result", {"result_id": out.final_verify_ref})["valid"] is False  # counted as a failure, not a crash
    assert out.llm_calls == llm.calls


def test_condition_b_has_no_verification_gate_or_number_check():
    llm = DebateFakeLLM()
    out, tools, rows = _run(llm, "debate_no_verify")
    assert out.error is None and out.winner == "efficiency"  # without verified clearance the judge sees only lengths
    called = {r["payload"]["tool"] for r in _events(rows, "tool_call")}
    assert "verify_path" not in called and "compare_paths" not in called
    assert all(g["payload"]["mode"] == "disabled" for g in _events(rows, "gate", "critique:"))
    assert out.state["verifications"][0]["disabled"] is True and out.state["retries"] == 0
    assert out.verdict["chosen_verify_ref"].startswith(("res_astar_", "res_dijkstra_"))
    payload = json.loads(llm.judge_prompts[0].split("CANDIDATES (JSON):\n", 1)[1].rsplit("\n\nDecide.", 1)[0])
    assert all("verified" not in c for c in payload["candidates"].values()) and "ignored_unverified_claims" not in payload["debate"]
    assert tools.call("get_result", {"result_id": out.final_verify_ref})["valid"] is True  # the RUNNER still verifies the final path
    assert out.tool_calls == 4 and out.llm_calls == llm.calls


def test_judge_number_mismatch_is_retried_once():
    llm = DebateFakeLLM(judge_mode="wrong_once")
    out, _, rows = _run(llm)
    assert [t for t in llm.tags if t.startswith("judge")] == ["judge:attempt1", "judge:attempt2"]
    assert out.verdict["quoted_numbers"] and out.state["judge_meta"]["flags"] == []
    assert any(r["payload"].get("number_check") == "failed" for r in _events(rows, "gate", "judge"))


def test_judge_still_wrong_after_retry_is_flagged_not_hidden():
    llm = DebateFakeLLM(judge_mode="always_wrong")
    out, _, rows = _run(llm)
    assert out.state["judge_meta"]["flags"] == ["number_check_failed"] and out.winner is not None
    assert any(r["payload"].get("error") == "judge_number_check_failed" for r in _events(rows, "error", "judge"))


def test_judge_that_quotes_nothing_is_asked_again():
    llm = DebateFakeLLM(judge_mode="no_quotes")
    out, _, _ = _run(llm)
    assert [t for t in llm.tags if t.startswith("judge")] == ["judge:attempt1", "judge:attempt2"]
    assert "number_check_failed" in out.state["judge_meta"]["flags"]


def test_rubric_totals_are_computed_in_code():
    out, _, _ = _run(DebateFakeLLM())
    totals = out.state["judge_meta"]["totals"]
    assert totals["safety"] == 8.0 and totals["efficiency"] == 5.0  # weights sum to 1


def test_rejects_non_debate_condition():
    try:
        run_debate_condition(SID, "single_agent", DebateFakeLLM(), InProcessToolClient(), engine="walk")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_langgraph_engine_matches_walk():
    pytest.importorskip("langgraph")
    a, _, _ = _run(DebateFakeLLM(will_revise={"efficiency": True}))
    tools = InProcessToolClient()
    b = run_debate_condition(SID, "robodebate", DebateFakeLLM(will_revise={"efficiency": True}), tools, engine="langgraph", run_id="lg-test")
    assert b.state["trace"] == a.state["trace"] and b.winner == a.winner and b.final_path == a.final_path
