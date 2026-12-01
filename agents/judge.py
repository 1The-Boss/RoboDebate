"""Judge (owned by B): code gate first, then LLM reasoning over verified metrics, then a number check.

  1. CODE GATE   : a path that is missing, unverified or invalid is disqualified.
     0 eligible candidates -> winner "none"; 1 -> that agent wins; the LLM is only called for 2.
  2. LLM         : scores both agents on every rubric criterion from rubric.json using verified numbers
                   and the gated debate, then names a winner. Schema-checked (agents/messages.py).
  3. NUMBER CHECK: every quoted number must match the stored result (tolerance in gate.py); on a
     mismatch the judge is asked once to redo its answer. Still wrong -> the verdict stands but is
     flagged in the returned meta and logged as an error.

In condition (b) (verify_enabled=False) there are no verified results: no code gate, no number
check, and the verdict cites planner result ids instead.
"""
from __future__ import annotations

import json
from typing import Optional

from agents.gate import check_quoted_numbers, collect_numbers, unsupported_numbers
from agents.llm import LLMOutputError, TransientLLMError
from agents.logging_utils import RunLogger
from agents.messages import make_judge_schema
from agents.prompts.debate import JUDGE_SYSTEM, judge_user
from agents.state_utils import AGENTS, gate_entry_for, latest_proposals
from shared.constants import SAFETY_MARGIN

VERIFIED_KEYS = ("valid", "length", "optimal_length", "length_ratio_vs_optimal", "min_clearance", "mean_clearance",
                 "cells_below_margin", "first_low_clearance_cell", "weighted_cost")
MAX_JUDGE_ATTEMPTS = 2


def _verdict(winner: str, ref: Optional[str], disqualified: list, rationale: str, scores: Optional[dict] = None, quoted: Optional[list] = None) -> dict:
    return {"winner": winner, "chosen_verify_ref": ref, "disqualified": disqualified, "scores": scores or {},
            "rationale": rationale, "quoted_numbers": quoted or []}


def weighted_totals(scores: dict, rubric: dict) -> dict:
    return {agent: round(sum(rubric["criteria"][c]["weight"] * v for c, v in row.items()), 3) for agent, row in scores.items()}


def _debate_summary(state: dict, verify_enabled: bool) -> dict:
    crits, ignored, rebuts = [], [], []
    for c in state.get("critiques", []):
        gate = gate_entry_for(state, c)
        kept, dropped = [], []
        for i, claim in enumerate(c["claims"]):
            status = gate["claims"][i]["status"] if gate else "unknown"
            row = {"text": claim["text"], "metric": claim["metric"], "value": claim["value"], "tool_result_ref": claim["tool_result_ref"]}
            if verify_enabled and status != "verified":
                dropped.append({**row, "why_ignored": gate["claims"][i]["reason"] if gate else "no gate result"})
            else:
                kept.append({**row, "status": status})
        if kept:
            crits.append({"author": c["author"], "target": c["target"], "claims": kept})
        ignored += [{"author": c["author"], "target": c["target"], **d} for d in dropped]
    for r in state.get("rebuttals", []):
        rebuts.append({"author": r["author"], "target": r["target"], "responses": r["responses"], "will_revise": r["will_revise"]})
    out = {"critiques": crits, "rebuttals": rebuts}
    if verify_enabled:
        out["ignored_unverified_claims"] = ignored
    return out


def run_judge(*, llm, tools, logger: RunLogger, state: dict, rubric: dict, verify_enabled: bool, scenario_id: str) -> tuple[dict, dict]:
    """Returns (verdict dict shaped like shared.schemas.JudgeVerdict, meta dict for logs and tests)."""
    meta: dict = {"disqualified": {}, "totals": None, "flags": [], "llm_used": False}
    latest = latest_proposals(state)
    cands: dict[str, dict] = {}

    for agent in AGENTS:
        p = latest.get(agent)
        if p is None:
            meta["disqualified"][agent] = "no proposal"
            continue
        planner = tools.call("get_result", {"result_id": p["planner_result_ref"]})
        entry = {"planner_result_ref": p["planner_result_ref"], "verify_result_ref": p.get("verify_result_ref"), "params": p["params"],
                 "justification": p["justification"], "claimed_metrics": p["claimed_metrics"],
                 "planner": {k: planner.get(k) for k in ("length", "cost", "nodes_expanded", "within_budget")}}
        if verify_enabled:
            ref = p.get("verify_result_ref")
            verify = tools.call("get_result", {"result_id": ref}) if ref else None
            if not verify or "error" in verify:
                meta["disqualified"][agent] = "no verification result"
                continue
            if not verify.get("valid"):
                meta["disqualified"][agent] = f"path failed verification (first violation at {verify.get('first_violation_cell')})"
                continue
            entry["verified"] = {k: verify.get(k) for k in VERIFIED_KEYS}
            entry["cite_ref"] = ref
        else:
            entry["cite_ref"] = p["planner_result_ref"]
        cands[agent] = entry

    dq = sorted(meta["disqualified"])
    if meta["disqualified"]:
        logger.event("judge", "gate", {"disqualified": meta["disqualified"]})

    if not cands:
        return _verdict("none", None, dq, "No candidate passed the code gate, so there is no winner."), meta
    if len(cands) == 1:
        (only, c), = cands.items()
        why = "; ".join(f"{a}: {r}" for a, r in meta["disqualified"].items())
        return _verdict(only, c["cite_ref"], dq, f"Only the {only} agent's path was eligible, so it wins by default ({why}).") , meta

    refs = {a: c["cite_ref"] for a, c in cands.items()}
    criteria = list(rubric["criteria"])
    schema = make_judge_schema(criteria, refs)
    payload = {"rubric": rubric["criteria"], "decision_rule": rubric["decision_rule"],
               "optimal_length": state.get("optimal_length"), "length_budget": state.get("length_budget"),
               "safety_margin": SAFETY_MARGIN, "candidates": cands, "debate": _debate_summary(state, verify_enabled)}
    messages = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": judge_user(payload)}]
    allowed = collect_numbers(payload) | {SAFETY_MARGIN}
    meta["llm_used"] = True

    parsed: Optional[dict] = None
    for attempt in range(1, MAX_JUDGE_ATTEMPTS + 1):
        try:
            parsed = llm.chat_json(messages, schema, tag=f"judge:attempt{attempt}")
        except (LLMOutputError, TransientLLMError) as exc:
            meta["flags"].append(f"judge failed: {type(exc).__name__}")
            logger.event("judge", "error", {"error": f"{type(exc).__name__}: {exc}"})
            return _verdict("none", None, dq, "The judge could not produce a valid verdict, so there is no winner."), meta
        problems = []
        if verify_enabled:
            problems = check_quoted_numbers(parsed["quoted_numbers"], tools)
            if not parsed["quoted_numbers"]:
                problems.append("you quoted no numbers; list every verified number your decision rests on")
        if not problems:
            break
        logger.event("judge", "gate", {"number_check": "failed", "attempt": attempt, "problems": problems})
        if attempt < MAX_JUDGE_ATTEMPTS:
            messages += [{"role": "assistant", "content": json.dumps(parsed)},
                         {"role": "user", "content": "Your answer was rejected by the number check:\n- " + "\n- ".join(problems) + "\nReply again with corrected values."}]
        else:
            meta["flags"].append("number_check_failed")
            logger.event("judge", "error", {"error": "judge_number_check_failed", "problems": problems})

    assert parsed is not None
    parsed["disqualified"] = dq
    extra = unsupported_numbers(parsed["rationale"], allowed)
    if extra and verify_enabled:
        meta["flags"].append(f"unsupported_numbers_in_rationale: {extra}")
    meta["totals"] = weighted_totals(parsed["scores"], rubric)
    return parsed, meta
