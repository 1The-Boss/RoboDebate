"""Real debate nodes (owned by B). `make_nodes(deps)` returns the dict that graph.walk / graph.build_graph take.

  propose  : each agent runs the tool loop and proposes a path (the path is copied from the planner result)
  critique : each agent critiques the opponent, citing verifier results; the EVIDENCE GATE checks every claim
  rebut    : each agent answers the critique against it
  revise   : agents that asked to revise (first pass) or failed verification (retries) propose again
  verify   : the graph itself calls verify_path on every latest proposal; the Safety path must also fit the length budget
  judge    : see agents/judge.py

An agent whose loop fails (out of steps, bad JSON, rate limit) simply has no proposal: there is NO
deterministic fallback, so LLM failures show up in the evaluation instead of being papered over.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agents.baseline import planner_path
from agents.gate import gate_critique
from agents.judge import run_judge
from agents.llm import LLMOutputError, TransientLLMError
from agents.logging_utils import RunLogger
from agents.messages import CritiqueSchema, make_rebuttal_parser, parse_proposal_draft
from agents.prompts import debate as P
from agents.state_utils import AGENTS, OTHER, critiques_against, gate_entry_for, last_verification, latest_proposals
from agents.tool_loop import AgentLoopError, run_tool_agent

LOOP_ERRORS = (AgentLoopError, LLMOutputError, TransientLLMError)
VERIFY_TOOLS = ("verify_path", "compare_paths")
BASE_TOOLS = ("plan_astar", "plan_dijkstra", "plan_floyd_warshall", "plan_prm", "plan_rrt", "recommend_planner", "get_result")


@dataclass
class Deps:
    llm: Any
    tools: Any
    logger: RunLogger
    scenario: dict
    rubric: dict
    verify_enabled: bool = True
    max_steps: dict = field(default_factory=lambda: {"propose": 6, "critique": 4, "rebut": 3, "revise": 6})
    tool_calls: int = 0

    @property
    def scenario_id(self) -> str:
        return self.scenario["scenario_id"]

    @property
    def allowed_tools(self) -> tuple:
        return BASE_TOOLS + (VERIFY_TOOLS if self.verify_enabled else ())

    def loop(self, node: str, system: str, user: str, parser: Callable, stage: str):
        counters: dict = {}
        try:
            return run_tool_agent(llm=self.llm, tools=self.tools, scenario_id=self.scenario_id, system=system, user=user,
                                  final_parser=parser, allowed_tools=self.allowed_tools, max_steps=self.max_steps[stage],
                                  logger=self.logger, node=node, counters=counters).final
        finally:
            self.tool_calls += counters.get("tool_calls", 0)


def _proposal_summary(deps: Deps, p: dict) -> dict:
    res = deps.tools.call("get_result", {"result_id": p["planner_result_ref"]})
    out = {"agent": p["agent"], "planner_result_ref": p["planner_result_ref"], "params": p["params"], "justification": p["justification"],
           "claimed_metrics": p["claimed_metrics"], "length": res.get("length"), "cost": res.get("cost"), "nodes_expanded": res.get("nodes_expanded")}
    if p.get("verify_result_ref"):
        out["verify_result_ref"] = p["verify_result_ref"]
    return out


def _make_proposal(deps: Deps, agent: str, rnd: int, stage: str, user: str, budget: int) -> tuple[Optional[dict], Optional[str]]:
    node = f"{stage}:{agent}"
    try:
        draft = deps.loop(node, P.system_prompt(agent, stage, budget, deps.verify_enabled), user, parse_proposal_draft, stage)
    except LOOP_ERRORS as exc:
        msg = f"{node}: {type(exc).__name__}: {exc}"
        deps.logger.event(node, "error", {"error": msg})
        return None, msg
    res, problem = planner_path(deps.tools, draft.planner_result_ref, deps.scenario_id)
    if problem:
        msg = f"{node}: {problem}"
        deps.logger.event(node, "error", {"error": msg})
        return None, msg
    proposal = {"agent": agent, "round": rnd, "planner_result_ref": draft.planner_result_ref, "verify_result_ref": None,
                "path": res["path"], "params": res["params"], "justification": draft.justification, "claimed_metrics": draft.claimed_metrics}
    deps.logger.event(node, "message", {"stage": "proposal", **{k: v for k, v in proposal.items() if k != "path"}, "path_cells": len(res["path"])})
    return proposal, None


def _credible_claims_against(state: dict, agent: str) -> list[str]:
    """Texts of claims against `agent` that the gate did not reject (verified, or unchecked in condition (b))."""
    texts = []
    for crit in critiques_against(state, agent):
        gate = gate_entry_for(state, crit)
        for i, claim in enumerate(crit["claims"]):
            if gate is None or gate["claims"][i]["status"] != "unverified":
                texts.append(claim["text"])
    return texts


def make_nodes(deps: Deps) -> dict:
    budget = lambda state: int(state.get("length_budget") or 0)  # noqa: E731

    def propose(state: dict) -> dict:
        props, errs = [], []
        for agent in AGENTS:
            p, err = _make_proposal(deps, agent, 0, "propose", P.propose_user(deps.scenario), budget(state))
            props.append(p) if p else errs.append(err)
        return {"round": 0, "proposals": props, "errors": errs, "trace": ["propose"]}

    def critique(state: dict) -> dict:
        latest, crits, gates, errs = latest_proposals(state), [], [], []
        rnd = state.get("round", 0)
        for author in AGENTS:
            target = OTHER[author]
            if author not in latest or target not in latest:
                continue
            node = f"critique:{author}"
            user = P.critique_user(author, _proposal_summary(deps, latest[author]), _proposal_summary(deps, latest[target]), deps.verify_enabled)
            try:
                claims = deps.loop(node, P.system_prompt(author, "critique", budget(state), deps.verify_enabled), user, CritiqueSchema.model_validate, "critique")["claims"]
            except LOOP_ERRORS as exc:
                errs.append(f"{node}: {type(exc).__name__}: {exc}")
                deps.logger.event(node, "error", {"error": errs[-1]})
                continue
            c, gate = gate_critique({"author": author, "target": target, "round": rnd, "claims": claims, "evidence_status": "unverified"},
                                    deps.tools, deps.scenario_id, enabled=deps.verify_enabled)
            deps.logger.event(node, "gate", gate)
            crits.append(c)
            gates.append(gate)
        return {"critiques": crits, "gate_results": gates, "errors": errs, "trace": ["critique"]}

    def rebut(state: dict) -> dict:
        rebuts, errs = [], []
        for author in AGENTS:
            for crit in critiques_against(state, author):
                node = f"rebut:{author}"
                parser = make_rebuttal_parser(len(crit["claims"]))
                try:
                    out = deps.loop(node, P.system_prompt(author, "rebut", budget(state), deps.verify_enabled),
                                    P.rebut_user(author, crit, gate_entry_for(state, crit)), parser, "rebut")
                except LOOP_ERRORS as exc:
                    errs.append(f"{node}: {type(exc).__name__}: {exc}")
                    deps.logger.event(node, "error", {"error": errs[-1]})
                    continue
                rebuts.append({"author": author, "target": crit["author"], "round": state.get("round", 0), **out})
        return {"rebuttals": rebuts, "errors": errs, "trace": ["rebut"]}

    def revise(state: dict) -> dict:
        retry = state.get("verification_ok") is False
        latest, reasons = latest_proposals(state), {}
        if retry:
            details = (last_verification(state) or {}).get("agents", {})
            for agent in AGENTS:
                d = details.get(agent, {"ok": False, "reason": "no proposal"})
                if not d["ok"]:
                    reasons[agent] = f"Verification failed: {d['reason']}. Fix this and propose again."
        else:
            for r in state.get("rebuttals", []):
                if r["round"] == state.get("round", 0) and r["will_revise"]:
                    texts = _credible_claims_against(state, r["author"])
                    reasons[r["author"]] = ("You told the opponent you would revise. " + (r.get("revision_hint") or "")
                                            + ("\nCriticism against you that stood up to checking: " + "; ".join(texts) if texts else ""))
        rnd, props, errs = state.get("round", 0) + (1 if reasons else 0), [], []
        for agent, reason in reasons.items():
            mine = latest.get(agent)
            summary = _proposal_summary(deps, mine) if mine else {"note": "you have no valid proposal yet"}
            p, err = _make_proposal(deps, agent, rnd, "revise", P.revise_user(agent, summary, reason), budget(state))
            props.append(p) if p else errs.append(err)
        return {"round": rnd, "retries": state.get("retries", 0) + (1 if retry else 0), "proposals": props, "errors": errs, "trace": ["revise"]}

    def verify(state: dict) -> dict:
        if not deps.verify_enabled:  # condition (b): no verification, no gate
            return {"verification_ok": True, "verifications": [{"round": state.get("round", 0), "disabled": True, "agents": {}}], "trace": ["verify"]}
        latest, details, copies = latest_proposals(state), {}, []
        for agent in AGENTS:
            p = latest.get(agent)
            if p is None:
                details[agent] = {"ok": False, "reason": "no proposal", "verify_ref": None}
                continue
            existing_ref = p.get("verify_result_ref")
            v = deps.tools.call("get_result", {"result_id": existing_ref}) if existing_ref else None
            if not v or "error" in v:
                v = deps.tools.call("verify_path", {"scenario_id": deps.scenario_id, "path": p["path"]})  # graph call: not an agent tool call
            if "error" in v:
                details[agent] = {"ok": False, "reason": f"verifier error {v['error']['code']}", "verify_ref": None}
                continue
            ok, reason = bool(v["valid"]), "valid"
            if not ok:
                reason = f"path invalid (first violation at {v['first_violation_cell']})"
            elif agent == "safety" and budget(state) and v["length"] > budget(state):
                ok, reason = False, f"length {v['length']} exceeds the length budget {budget(state)}"
            if v["result_id"] != existing_ref:
                copies.append({**p, "verify_result_ref": v["result_id"]})
            details[agent] = {"ok": ok, "reason": reason, "verify_ref": v["result_id"], "length": v["length"], "min_clearance": v["min_clearance"]}
        ok_all = all(d["ok"] for d in details.values())
        deps.logger.event("verify", "gate", {"verification_ok": ok_all, "agents": details})
        return {"verification_ok": ok_all, "proposals": copies, "verifications": [{"round": state.get("round", 0), "disabled": False, "agents": details}], "trace": ["verify"]}

    def judge(state: dict) -> dict:
        verdict, meta = run_judge(llm=deps.llm, tools=deps.tools, logger=deps.logger, state=state, rubric=deps.rubric,
                                  verify_enabled=deps.verify_enabled, scenario_id=deps.scenario_id)
        deps.logger.event("judge", "verdict", {**verdict, "meta": meta})
        return {"verdict": verdict, "judge_meta": meta, "trace": ["judge"]}

    return {"propose": propose, "critique": critique, "rebut": rebut, "revise": revise, "verify": verify, "judge": judge}
