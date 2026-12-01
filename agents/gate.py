"""Evidence gate and judge number checker (owned by B). No third-party imports.

Gate rule (contracts.md section 5): a claim is VERIFIED only if it cites a stored tool result
and, when it states a number, that number matches the result. Everything else is UNVERIFIED and
carries no weight. In condition (b) the gate is disabled: every claim is accepted unchecked.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

FLOAT_TOL = 0.05
INT_TOL = 1e-6
_NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
VERIFIER_PREFIXES = ("res_verify_", "res_compare_")


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def numbers_match(claimed: float, actual: Any) -> bool:
    """Contract tolerance: 1e-6 when the stored value is an integer, 0.05 when it is a float."""
    if not _is_num(actual):
        return False
    tol = INT_TOL if isinstance(actual, int) else FLOAT_TOL
    return abs(float(claimed) - float(actual)) <= tol


def gate_claim(claim: dict, tools, scenario_id: str) -> dict:
    ref = claim.get("tool_result_ref")
    if not ref:
        return {"status": "unverified", "reason": "no tool_result_ref"}
    res = tools.call("get_result", {"result_id": ref})
    if "error" in res:
        return {"status": "unverified", "reason": f"{ref} does not exist"}
    if res.get("scenario_id") != scenario_id:
        return {"status": "unverified", "reason": f"{ref} belongs to a different scenario"}
    metric, value = claim.get("metric"), claim.get("value")
    if metric is not None and value is not None:
        actual = res.get(metric)
        if not _is_num(actual):
            return {"status": "unverified", "reason": f"{ref} has no numeric field {metric!r}"}
        if not numbers_match(value, actual):
            return {"status": "unverified", "reason": f"claimed {metric}={value} but {ref} says {actual}"}
        return {"status": "verified", "reason": f"{metric}={actual} confirmed by {ref}"}
    if not ref.startswith(VERIFIER_PREFIXES):
        return {"status": "unverified", "reason": "a claim without a checkable number must cite a verifier result"}
    return {"status": "verified", "reason": f"cites verifier result {ref}"}


def gate_critique(critique: dict, tools, scenario_id: str, enabled: bool = True) -> tuple[dict, dict]:
    """Returns (critique with evidence_status set, gate log entry)."""
    entries = []
    for i, claim in enumerate(critique["claims"]):
        verdict = gate_claim(claim, tools, scenario_id) if enabled else {"status": "unchecked", "reason": "gate disabled (condition b)"}
        entries.append({"index": i, **verdict})
    verified = any(e["status"] == "verified" for e in entries)
    checked = {**critique, "evidence_status": "verified" if verified else "unverified"}
    return checked, {"author": critique["author"], "target": critique["target"], "round": critique["round"],
                     "mode": "enforced" if enabled else "disabled", "claims": entries, "evidence_status": checked["evidence_status"]}


# ---------------------------- judge number checker ---------------------------------------
def check_quoted_numbers(quoted: Iterable[dict], tools) -> list[str]:
    """Compare every number the judge quoted against the stored result. Returns mismatch messages."""
    problems = []
    for q in quoted:
        res = tools.call("get_result", {"result_id": q["tool_result_ref"]})
        if "error" in res:
            problems.append(f"{q['label']}: {q['tool_result_ref']} does not exist")
        elif not _is_num(res.get(q["field"])):
            problems.append(f"{q['label']}: {q['tool_result_ref']} has no numeric field {q['field']!r}")
        elif not numbers_match(q["value"], res[q["field"]]):
            problems.append(f"{q['label']}: you wrote {q['field']}={q['value']} but {q['tool_result_ref']} says {res[q['field']]}")
    return problems


def collect_numbers(obj: Any) -> set[float]:
    out: set[float] = set()
    if _is_num(obj):
        out.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out |= collect_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= collect_numbers(v)
    return out


def unsupported_numbers(text: str, allowed: set[float]) -> list[float]:
    """Numbers in free text that appear in no verified data (small counts up to 3 are ignored)."""
    bad = []
    for m in _NUM_RE.findall(text):
        x = float(m)
        if x <= 3 and x == int(x):
            continue
        if not any(abs(x - a) <= FLOAT_TOL for a in allowed):
            bad.append(x)
    return bad
