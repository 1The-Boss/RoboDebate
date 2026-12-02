import json

from backend import tools
from backend.store import ResultStore
from shared.constants import is_result_id


def _fresh():
    st = ResultStore()
    sc = tools.get_scenario(21, store=st)
    return st, sc, sc["scenario_id"]


def test_end_to_end_flow_and_json_serializable():
    st, sc, sid = _fresh()
    a = tools.plan_astar(sid, store=st)
    d = tools.plan_dijkstra(sid, 16.0, length_budget=45, store=st)
    v = tools.verify_path(sid, a["path"], store=st)
    c = tools.compare_paths(sid, a["path"], d["path"], store=st)
    json.dumps([sc, a, d, v, c])
    assert a["found"] and d["found"] and d["within_budget"] is True and v["valid"]
    assert c["shorter"] == "a" and c["safer"] == "b" and c["length_delta"] == -2


def test_result_ids_valid_unique_and_increasing():
    st, sc, sid = _fresh()
    a = tools.plan_astar(sid, store=st)
    d = tools.plan_dijkstra(sid, 4.0, store=st)
    v = tools.verify_path(sid, a["path"], store=st)
    ids = [a["result_id"], d["result_id"], v["result_id"]]
    assert all(is_result_id(i) for i in ids) and len(set(ids)) == 3
    assert ids == sorted(ids)


def test_get_result_roundtrip_and_missing():
    st, sc, sid = _fresh()
    a = tools.plan_astar(sid, store=st)
    assert tools.get_result(a["result_id"], store=st) == a
    assert tools.get_result("res_astar_9999", store=st)["error"]["code"] == "RESULT_NOT_FOUND"


def test_compare_creates_two_verify_results():
    st, sc, sid = _fresh()
    a = tools.plan_astar(sid, store=st)
    d = tools.plan_dijkstra(sid, 16.0, store=st)
    c = tools.compare_paths(sid, a["path"], d["path"], store=st)
    va, vb = (tools.get_result(c[k], store=st) for k in ("a_verify_ref", "b_verify_ref"))
    assert va["length"] == a["length"] and vb["length"] == d["length"]
    assert c["min_clearance_delta"] == round(va["min_clearance"] - vb["min_clearance"], 4)


def test_errors():
    st, sc, sid = _fresh()
    assert tools.plan_astar("s999-20x20-d5", store=st)["error"]["code"] == "SCENARIO_NOT_FOUND"
    assert tools.plan_astar(sid, heuristic_weight=0.5, store=st)["error"]["code"] == "INVALID_ARGUMENT"
    assert tools.plan_dijkstra(sid, -1.0, store=st)["error"]["code"] == "INVALID_ARGUMENT"
    assert tools.plan_dijkstra(sid, 1.0, length_budget=-3, store=st)["error"]["code"] == "INVALID_ARGUMENT"
    assert tools.verify_path(sid, [[0]], store=st)["error"]["code"] == "INVALID_ARGUMENT"
    assert tools.compare_paths(sid, "x", [[0, 0]], store=st)["error"]["code"] == "INVALID_ARGUMENT"
    assert tools.get_scenario(1, rows=2, store=st)["error"]["code"] == "INVALID_ARGUMENT"


def test_verify_bad_path_is_a_result_not_an_error():
    st, sc, sid = _fresh()
    v = tools.verify_path(sid, [[0, 0], [5, 5]], store=st)
    assert "error" not in v and v["valid"] is False and v["result_id"].startswith("res_verify_")


def test_get_scenario_is_deterministic_and_registers():
    st = ResultStore()
    assert tools.get_scenario(3, store=st) == tools.get_scenario(3, store=st)
    assert tools.get_scenario(3, 12, 14, 0.1, store=st)["scenario_id"] == "s3-12x14-d10"


def test_store_reset():
    st, sc, sid = _fresh()
    st.reset()
    assert tools.plan_astar(sid, store=st)["error"]["code"] == "SCENARIO_NOT_FOUND"


def test_register_scenario_reuses_cached_record():
    st = ResultStore()
    sc = tools.get_scenario(21, store=st)
    rec1 = st.get_scenario_record(sc["scenario_id"])
    rec2 = st.register_scenario(sc)
    assert rec1 is rec2
