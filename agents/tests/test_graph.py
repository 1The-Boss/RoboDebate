import pytest

from agents import graph
from shared.constants import MAX_REVISION_RETRIES

HAPPY = ["propose", "critique", "rebut", "revise", "verify", "judge"]


def test_happy_path_visits_every_node_once_in_order():
    state, visited = graph.walk(graph.initial_state("s1"))
    assert visited == HAPPY and state["verification_ok"] is True and state["retries"] == 0
    assert state["verdict"]["winner"] == "none"
    assert [p["agent"] for p in state["proposals"][:2]] == ["efficiency", "safety"]


def test_failed_verification_routes_back_to_revise():
    state, visited = graph.walk(graph.initial_state("s1", simulate_verify_failures=1))
    assert visited == HAPPY[:5] + ["revise", "verify", "judge"] and state["retries"] == 1


def test_retries_are_capped():
    state, visited = graph.walk(graph.initial_state("s1", simulate_verify_failures=10))
    assert state["retries"] == MAX_REVISION_RETRIES and visited.count("revise") == 1 + MAX_REVISION_RETRIES
    assert visited[-1] == "judge" and state["verification_ok"] is False


def test_condition_b_does_not_retry_on_failure():
    s = graph.initial_state("s1", condition="debate_no_verify", simulate_verify_failures=10)
    assert s["verify_gating"] is False
    state, visited = graph.walk(s)
    assert visited == HAPPY and state["retries"] == 0


def test_initial_state_flags():
    assert graph.initial_state("s1")["verify_gating"] is True
    assert graph.initial_state("s1", condition="robodebate")["condition"] == "robodebate"
    assert graph.initial_state("s1", round=3)["round"] == 3
    assert {"optimal_length", "length_budget", "judge_meta"} <= set(graph.DebateState.__annotations__)


def test_accumulating_keys_merge_instead_of_overwrite():
    state, _ = graph.walk(graph.initial_state("s1", simulate_verify_failures=1))
    assert len(state["verifications"]) == 2 and state["trace"].count("verify") == 2
    assert len(state["proposals"]) == 2 + 2  # two initial + one per revise


def test_walk_guards_against_infinite_loops():
    def always_fail(state):
        return {"verification_ok": False, "trace": ["verify"]}

    nodes = dict(graph.NODES, verify=always_fail)
    # route sends it back to revise until retries are exhausted, then to judge, so it terminates
    _, visited = graph.walk(graph.initial_state("s1"), nodes=nodes)
    assert visited[-1] == "judge"
    # a router that never terminates must be stopped by max_steps
    broken = dict(graph.CONDITIONAL)
    graph.CONDITIONAL["verify"] = (lambda s: "revise", {"revise": "revise", "judge": "judge"})
    try:
        with pytest.raises(RuntimeError) if hasattr(pytest, "raises") else _Expect(RuntimeError):
            graph.walk(graph.initial_state("s1"), max_steps=12)
    finally:
        graph.CONDITIONAL.clear()
        graph.CONDITIONAL.update(broken)


class _Expect:  # tiny stand-in for pytest.raises, so this file also runs under the no-pytest test runner
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"expected {self.exc.__name__}")
        return issubclass(et, self.exc)


def test_route_after_verify_directly():
    f = graph.route_after_verify
    assert f({"verification_ok": True}) == "judge"
    assert f({"verification_ok": False, "retries": 0}) == "revise"
    assert f({"verification_ok": False, "retries": MAX_REVISION_RETRIES}) == "judge"
    assert f({"verification_ok": False, "retries": 0, "verify_gating": False}) == "judge"


def test_state_is_json_serialisable_after_a_run():
    import json

    state, _ = graph.walk(graph.initial_state("s1", simulate_verify_failures=1))
    json.dumps(state)  # the SQLite checkpointer needs this


def test_langgraph_matches_walk():
    pytest.importorskip("langgraph")
    for failures in (0, 1, 10):
        init = graph.initial_state("s1", simulate_verify_failures=failures)
        expected_state, expected_visited = graph.walk(init)
        final = graph.run_graph(init, run_id=f"t-{failures}")
        assert final["trace"] == expected_visited and final["retries"] == expected_state["retries"]


def test_langgraph_sqlite_checkpointing(tmp_path=None):
    pytest.importorskip("langgraph")
    pytest.importorskip("langgraph.checkpoint.sqlite")
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cp.sqlite")
        final = graph.run_graph(graph.initial_state("s1"), run_id="cp-1", checkpoint_path=path)
        assert final["trace"] == HAPPY and os.path.getsize(path) > 0
