from agents.judge import run_judge, weighted_totals
from agents.logging_utils import RunLogger
from agents.scenario_utils import ensure_scenario
from agents.state_utils import load_rubric
from agents.tests.helpers import ScriptedLLM
from agents.tool_client import InProcessToolClient

SID = "s21-20x20-d5"
LOG = RunLogger("j", enabled=False)


def _proposal(tools, agent, planner, verify_path=None):
    v = tools.call("verify_path", {"scenario_id": SID, "path": verify_path or planner["path"]})
    return {"agent": agent, "round": 0, "planner_result_ref": planner["result_id"], "verify_result_ref": v["result_id"], "path": planner["path"],
            "params": planner["params"], "justification": "because", "claimed_metrics": {}}, v


def _judge(tools, proposals, llm=None, verify_enabled=True):
    state = {"proposals": proposals, "critiques": [], "rebuttals": [], "gate_results": [], "optimal_length": 38, "length_budget": 44}
    return run_judge(llm=llm or ScriptedLLM([]), tools=tools, logger=LOG, state=state, rubric=load_rubric(), verify_enabled=verify_enabled, scenario_id=SID)


def _world():
    t = InProcessToolClient()
    ensure_scenario(t, SID)
    return t, t.call("plan_astar", {"scenario_id": SID}), t.call("plan_dijkstra", {"scenario_id": SID, "lam": 16})


def test_one_invalid_path_is_disqualified_without_calling_the_llm():
    t, a, d = _world()
    eff, _ = _proposal(t, "efficiency", a, verify_path=[[0, 0], [19, 19]])  # a path that does not connect: verifies invalid
    saf, v = _proposal(t, "safety", d)
    llm = ScriptedLLM([])
    verdict, meta = _judge(t, [eff, saf], llm)
    assert llm.calls == 0 and verdict["winner"] == "safety" and verdict["chosen_verify_ref"] == v["result_id"]
    assert verdict["disqualified"] == ["efficiency"] and "path failed verification" in meta["disqualified"]["efficiency"]
    assert "wins by default" in verdict["rationale"] and meta["llm_used"] is False


def test_both_invalid_means_no_winner():
    t, a, d = _world()
    bad = [[0, 0], [19, 19]]
    verdict, _ = _judge(t, [_proposal(t, "efficiency", a, bad)[0], _proposal(t, "safety", d, bad)[0]])
    assert verdict["winner"] == "none" and verdict["chosen_verify_ref"] is None and verdict["disqualified"] == ["efficiency", "safety"]


def test_missing_proposal_and_missing_verification():
    t, a, d = _world()
    eff, _ = _proposal(t, "efficiency", a)
    verdict, meta = _judge(t, [eff])
    assert verdict["winner"] == "efficiency" and meta["disqualified"] == {"safety": "no proposal"}
    unverified = {**eff, "verify_result_ref": None}
    verdict, meta = _judge(t, [unverified])
    assert verdict["winner"] == "none" and meta["disqualified"]["efficiency"] == "no verification result"


def test_llm_failure_gives_no_verdict_not_a_crash():
    from agents.llm import LLMOutputError

    class Broken(ScriptedLLM):
        def chat_json(self, messages, schema, tag=""):
            raise LLMOutputError("prose again")

    t, a, d = _world()
    verdict, meta = _judge(t, [_proposal(t, "efficiency", a)[0], _proposal(t, "safety", d)[0]], Broken([]))
    assert verdict["winner"] == "none" and meta["flags"] == ["judge failed: LLMOutputError"]


def test_judge_with_two_valid_candidates_uses_the_llm_and_the_checker():
    t, a, d = _world()
    eff, ve = _proposal(t, "efficiency", a)
    saf, vs = _proposal(t, "safety", d)
    scores = {x: {c: 7 for c in load_rubric()["criteria"]} for x in ("efficiency", "safety")}
    good = {"winner": "safety", "chosen_verify_ref": vs["result_id"], "scores": scores, "rationale": "Safety has fewer cells below the margin.",
            "quoted_numbers": [{"label": "unsafe", "field": "cells_below_margin", "value": vs["cells_below_margin"], "tool_result_ref": vs["result_id"]}]}
    llm = ScriptedLLM([good])
    verdict, meta = _judge(t, [eff, saf], llm)
    assert llm.calls == 1 and verdict["winner"] == "safety" and meta["flags"] == [] and meta["totals"]["safety"] == 7.0
    # a wrong number is rejected once, the retry is accepted
    bad = {**good, "quoted_numbers": [{**good["quoted_numbers"][0], "value": 99}]}
    llm2 = ScriptedLLM([bad, good])
    verdict2, meta2 = _judge(t, [eff, saf], llm2)
    assert llm2.calls == 2 and meta2["flags"] == []
    assert "rejected by the number check" in llm2.seen[1][-1]["content"] and "cells_below_margin=99" in llm2.seen[1][-1]["content"]


def test_unsupported_number_in_rationale_is_flagged():
    t, a, d = _world()
    eff, _ = _proposal(t, "efficiency", a)
    saf, vs = _proposal(t, "safety", d)
    scores = {x: {c: 7 for c in load_rubric()["criteria"]} for x in ("efficiency", "safety")}
    answer = {"winner": "safety", "chosen_verify_ref": vs["result_id"], "scores": scores, "rationale": "Safety is 87.5 percent safer overall.",
              "quoted_numbers": [{"label": "m", "field": "min_clearance", "value": vs["min_clearance"], "tool_result_ref": vs["result_id"]}]}
    _, meta = _judge(t, [eff, saf], ScriptedLLM([answer]))
    assert meta["flags"] == ["unsupported_numbers_in_rationale: [87.5]"]


def test_weighted_totals_and_rubric_validity():
    rubric = load_rubric()
    assert abs(sum(c["weight"] for c in rubric["criteria"].values()) - 1.0) < 1e-9
    assert weighted_totals({"a": {c: 10 for c in rubric["criteria"]}}, rubric) == {"a": 10.0}
