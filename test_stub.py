"""The stub must return exactly what the real backend returns for its one canned scenario."""
from backend import stub_server as stub
from backend import tools
from backend.store import ResultStore


def _strip(d, *extra):
    return {k: v for k, v in d.items() if k not in ("result_id",) + extra}


def test_stub_matches_real_backend():
    st = ResultStore()
    sc = stub.get_scenario()
    real_sc = tools.get_scenario(sc["seed"], sc["rows"], sc["cols"], sc["density"], store=st)
    assert sc == real_sc
    sid = sc["scenario_id"]

    assert _strip(stub.plan_astar(sid)) == _strip(tools.plan_astar(sid, store=st))
    for lam, budget in ((16.0, None), (16.0, 39), (16.0, 45)):
        assert _strip(stub.plan_dijkstra(sid, lam, budget)) == _strip(tools.plan_dijkstra(sid, lam, budget, store=st))
    # lam == 0 in the stub returns the efficient path; the real one is also a shortest path
    assert stub.plan_dijkstra(sid, 0.0)["length"] == tools.plan_dijkstra(sid, 0.0, store=st)["length"]

    a, d = stub.plan_astar(sid), stub.plan_dijkstra(sid, 16.0)
    assert _strip(stub.verify_path(sid, a["path"])) == _strip(tools.verify_path(sid, a["path"], store=st))
    assert _strip(stub.verify_path(sid, d["path"])) == _strip(tools.verify_path(sid, d["path"], store=st))
    sc_c, rc_c = stub.compare_paths(sid, a["path"], d["path"]), tools.compare_paths(sid, a["path"], d["path"], store=st)
    assert _strip(sc_c, "a_verify_ref", "b_verify_ref") == _strip(rc_c, "a_verify_ref", "b_verify_ref")


def test_stub_get_result_and_errors():
    sid = stub.get_scenario()["scenario_id"]
    a = stub.plan_astar(sid)
    assert stub.get_result(a["result_id"]) == a
    assert stub.get_result("res_astar_9999")["error"]["code"] == "RESULT_NOT_FOUND"
    assert stub.plan_astar("nope")["error"]["code"] == "SCENARIO_NOT_FOUND"
    assert stub.verify_path(sid, [[0, 0]])["error"]["code"] == "INVALID_ARGUMENT"
    assert stub.plan_dijkstra(sid, -1)["error"]["code"] == "INVALID_ARGUMENT"
