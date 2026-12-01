from agents.gate import (check_quoted_numbers, collect_numbers, gate_claim, gate_critique, numbers_match, unsupported_numbers)
from agents.scenario_utils import ensure_scenario
from agents.tool_client import InProcessToolClient

SID = "s21-20x20-d5"


def _world():
    t = InProcessToolClient()
    ensure_scenario(t, SID)
    a = t.call("plan_astar", {"scenario_id": SID})
    v = t.call("verify_path", {"scenario_id": SID, "path": a["path"]})
    return t, a, v


def test_numbers_match_tolerances():
    assert numbers_match(40.0, 40) and not numbers_match(40.5, 40)          # integers: exact
    assert numbers_match(1.04, 1.0) and not numbers_match(1.06, 1.0)        # floats: 0.05
    assert not numbers_match(1.0, None) and not numbers_match(1.0, "1.0") and not numbers_match(1.0, True)


def test_gate_claim_verified_unverified_variants():
    t, a, v = _world()
    claim = lambda **kw: {"text": "x" * 6, "metric": None, "value": None, "tool_result_ref": None, **kw}  # noqa: E731
    g = lambda c: gate_claim(c, t, SID)  # noqa: E731
    assert g(claim(metric="min_clearance", value=v["min_clearance"], tool_result_ref=v["result_id"]))["status"] == "verified"
    assert g(claim(metric="length", value=a["length"], tool_result_ref=a["result_id"]))["status"] == "verified"
    assert "no tool_result_ref" in g(claim())["reason"]
    assert "does not exist" in g(claim(tool_result_ref="res_verify_9999"))["reason"]
    assert "says" in g(claim(metric="min_clearance", value=v["min_clearance"] + 5, tool_result_ref=v["result_id"]))["reason"]
    assert "no numeric field" in g(claim(metric="mean_clearance", value=1.0, tool_result_ref=a["result_id"]))["reason"]
    assert g(claim(tool_result_ref=v["result_id"]))["status"] == "verified"            # qualitative, but cites a verifier result
    assert g(claim(tool_result_ref=a["result_id"]))["status"] == "unverified"          # qualitative citing a planner result
    other = InProcessToolClient()
    ensure_scenario(other, "s3-20x20-d5")
    foreign = other.call("plan_astar", {"scenario_id": "s3-20x20-d5"})["result_id"]    # same id text, other scenario
    assert g(claim(metric="length", value=1.0, tool_result_ref=foreign))["status"] == "unverified"


def test_gate_critique_sets_status_and_entry():
    t, a, v = _world()
    crit = {"author": "safety", "target": "efficiency", "round": 0, "evidence_status": "unverified", "claims": [
        {"text": "no evidence here", "metric": None, "value": None, "tool_result_ref": None},
        {"text": "clearance is low", "metric": "min_clearance", "value": v["min_clearance"], "tool_result_ref": v["result_id"]}]}
    checked, entry = gate_critique(crit, t, SID)
    assert checked["evidence_status"] == "verified" and entry["mode"] == "enforced"
    assert [c["status"] for c in entry["claims"]] == ["unverified", "verified"]
    only_bad = {**crit, "claims": crit["claims"][:1]}
    assert gate_critique(only_bad, t, SID)[0]["evidence_status"] == "unverified"


def test_gate_disabled_accepts_everything_but_labels_it():
    t, a, v = _world()
    crit = {"author": "safety", "target": "efficiency", "round": 0, "evidence_status": "unverified",
            "claims": [{"text": "anything goes", "metric": None, "value": None, "tool_result_ref": None}]}
    checked, entry = gate_critique(crit, t, SID, enabled=False)
    assert entry["mode"] == "disabled" and entry["claims"][0]["status"] == "unchecked" and checked["evidence_status"] == "unverified"


def test_check_quoted_numbers():
    t, a, v = _world()
    q = lambda **kw: {"label": "L", "field": "min_clearance", "value": v["min_clearance"], "tool_result_ref": v["result_id"], **kw}  # noqa: E731
    assert check_quoted_numbers([q()], t) == []
    assert "says" in check_quoted_numbers([q(value=v["min_clearance"] + 1)], t)[0]
    assert "does not exist" in check_quoted_numbers([q(tool_result_ref="res_verify_9999")], t)[0]
    assert "no numeric field" in check_quoted_numbers([q(field="nonsense")], t)[0]
    assert check_quoted_numbers([q(field="length", value=a["length"], tool_result_ref=a["result_id"])], t) == []


def test_unsupported_numbers():
    allowed = collect_numbers({"length": 40, "min_clearance": 1.0, "cell": [3, 7], "x": {"y": 2.24}})
    assert unsupported_numbers("Length 40 beats 3 other options; clearance 1.0 and 2.24.", allowed) == []
    assert unsupported_numbers("It saves 17 cells and is 99.5% safe", allowed) == [17.0, 99.5]
    assert collect_numbers({"ok": True, "n": 5}) == {5.0}  # booleans are not numbers
