import pytest

pytest.importorskip("pydantic")

from pydantic import ValidationError  # noqa: E402

from shared.schemas import (  # noqa: E402
    AgentRole, Claim, Critique, EvalRow, JudgeVerdict, LogEvent, PlannerResult, Proposal,
    QuotedNumber, Rebuttal, RebuttalPoint, RunCondition, RunResult, Scenario,
)

REF = "res_verify_0001"


def _planner(**over):
    base = dict(result_id="res_astar_0001", tool="plan_astar", scenario_id="s1", params={"heuristic_weight": 1.0},
                found=True, path=[[0, 0], [0, 1]], length=1, cost=1.0, nodes_expanded=3)
    base.update(over)
    return PlannerResult(**base)


def _roundtrip(model):
    return type(model).model_validate_json(model.model_dump_json())


def test_good_planner_result_parses_and_roundtrips():
    r = _planner()
    assert r.path == [(0, 0), (0, 1)]  # lists become tuples
    assert _roundtrip(r) == r


def test_bad_result_id_rejected():
    for bad in ("bad", "res_astar_1", "res_foo_0001", "RES_astar_0001"):
        with pytest.raises(ValidationError):
            _planner(result_id=bad)


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        _planner(surprise=1)


def test_scenario_validation():
    grid = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    ok = Scenario(scenario_id="s1", seed=1, rows=3, cols=3, density=0.1, grid=grid, start=(0, 0), goal=(2, 2))
    assert _roundtrip(ok) == ok
    with pytest.raises(ValidationError):  # start on obstacle
        Scenario(scenario_id="s1", seed=1, rows=3, cols=3, density=0.1,
                 grid=[[1, 0, 0], [0, 0, 0], [0, 0, 0]], start=(0, 0), goal=(2, 2))
    with pytest.raises(ValidationError):  # shape mismatch
        Scenario(scenario_id="s1", seed=1, rows=3, cols=3, density=0.1, grid=[[0, 0], [0, 0]], start=(0, 0), goal=(1, 1))
    with pytest.raises(ValidationError):  # start == goal
        Scenario(scenario_id="s1", seed=1, rows=3, cols=3, density=0.1, grid=grid, start=(1, 1), goal=(1, 1))


def test_judge_needs_evidence_for_winner():
    with pytest.raises(ValidationError):
        JudgeVerdict(winner="safety", scores={}, rationale="x" * 25)
    ok = JudgeVerdict(winner="safety", chosen_verify_ref=REF, scores={"safety": {"validity": 10.0}},
                      rationale="Safety path is valid and has far fewer low-clearance cells.",
                      quoted_numbers=[QuotedNumber(label="safety min", field="min_clearance", value=2.0, tool_result_ref=REF)])
    assert _roundtrip(ok) == ok
    assert JudgeVerdict(winner="none", scores={}, rationale="Both paths were invalid, so nobody wins.").chosen_verify_ref is None


def test_messages_roundtrip():
    prop = Proposal(agent=AgentRole.efficiency, round=0, planner_result_ref="res_astar_0001", path=[[0, 0], [0, 1]],
                    params={"heuristic_weight": 1.0}, justification="Plain A* gives the shortest path.")
    crit = Critique(author=AgentRole.safety, target=AgentRole.efficiency, round=0,
                    claims=[Claim(text="Path hugs a wall near row 3.", metric="min_clearance", value=1.0, tool_result_ref=REF),
                            Claim(text="Probably risky overall.")])
    reb = Rebuttal(author=AgentRole.efficiency, target=AgentRole.safety, round=0,
                   responses=[RebuttalPoint(claim_index=0, stance="partially_concede", text="Clearance 1.0 is tolerable.")])
    for m in (prop, crit, reb):
        assert _roundtrip(m) == m
    assert crit.evidence_status == "unverified"  # default until the graph's gate sets it
    assert crit.claims[1].tool_result_ref is None


def test_claim_ref_must_look_like_a_result_id():
    with pytest.raises(ValidationError):
        Claim(text="Cites a made-up id.", tool_result_ref="trust-me")


def test_critique_needs_at_least_one_claim():
    with pytest.raises(ValidationError):
        Critique(author=AgentRole.safety, target=AgentRole.efficiency, round=0, claims=[])


def test_run_result_eval_row_log_event():
    rr = RunResult(run_id="r1", scenario_id="s1", condition=RunCondition.robodebate, final_path=[[0, 0], [0, 1]],
                   final_verify_ref=REF, winner="safety", llm_calls=7, tool_calls=9, log_path="logs/r1.jsonl")
    assert _roundtrip(rr) == rr
    EvalRow(scenario_id="s1", seed=1, condition="single_agent", valid=True, collisions=0, length_ratio_vs_optimal=1.0,
            min_clearance=1.0, weighted_cost=10.0, llm_calls=1, tool_calls=2)
    ev = LogEvent(run_id="r1", seq=0, ts="2026-11-29T10:00:00Z", node="propose", kind="message", payload={"a": 1})
    assert _roundtrip(ev) == ev
