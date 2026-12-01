"""Every tool output must parse under the shared Pydantic schemas. Skipped if pydantic is missing."""
import pytest

pytest.importorskip("pydantic")

from backend import stub_server as stub  # noqa: E402
from backend import tools  # noqa: E402
from backend.store import ResultStore  # noqa: E402
from shared.schemas import (  # noqa: E402
    CompareResult, PlannerResult, Scenario, ToolError, VerifyResult,
)


def _check_all(mod_scenario, plan_astar, plan_dijkstra, verify_path, compare_paths):
    sc = Scenario.model_validate(mod_scenario)
    a = PlannerResult.model_validate(plan_astar(sc.scenario_id))
    d = PlannerResult.model_validate(plan_dijkstra(sc.scenario_id, 16.0, 45))
    v = VerifyResult.model_validate(verify_path(sc.scenario_id, [list(c) for c in a.path]))
    bad_output = verify_path(sc.scenario_id, [[0, 0], [9, 9]])
    if "error" in bad_output:  # the canned stub rejects paths it did not produce
        ToolError.model_validate(bad_output)
        bad_valid = None
    else:
        bad_valid = VerifyResult.model_validate(bad_output).valid
    c = CompareResult.model_validate(compare_paths(sc.scenario_id, [list(x) for x in a.path], [list(x) for x in d.path]))
    return a, d, v, bad_valid, c


def test_real_backend_outputs_match_schemas():
    st = ResultStore()
    sc = tools.get_scenario(21, store=st)
    a, d, v, bad, c = _check_all(
        sc,
        lambda s: tools.plan_astar(s, store=st),
        lambda s, lam, b: tools.plan_dijkstra(s, lam, b, store=st),
        lambda s, p: tools.verify_path(s, p, store=st),
        lambda s, pa, pb: tools.compare_paths(s, pa, pb, store=st),
    )
    assert bad is False
    assert v.valid and c.shorter == "a"


def test_stub_outputs_match_schemas():
    _, _, _, bad, _ = _check_all(
        stub.get_scenario(), stub.plan_astar, stub.plan_dijkstra, stub.verify_path, stub.compare_paths,
    )
    assert bad is None


def test_error_shape_matches_schema():
    ToolError.model_validate(tools.plan_astar("nope", store=ResultStore()))
