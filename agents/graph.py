"""Debate graph SKELETON (owned by B). Day 1: stub nodes + real routing + SQLite checkpointing.

Topology:  propose -> critique -> rebut -> revise -> verify --(ok, or retries used up)--> judge -> END
                                              ^_____________|  (verification failed, retries left)

The node functions below are stubs that return placeholder data. Day 2 replaces them one at
a time; the topology, state and routing stay as they are.

The topology is plain data (NODES / EDGES / CONDITIONAL), so it can be registered with
LangGraph (`build_graph`) AND walked by a tiny interpreter (`walk`) that needs no third-party
packages. Tests use `walk` to check routing everywhere; with langgraph installed they also
check that the compiled graph visits the same nodes.

State must stay JSON-serialisable (the SQLite checkpointer stores it).
"""
from __future__ import annotations

import operator
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Callable, Optional, TypedDict

from shared.constants import MAX_REVISION_RETRIES

END = "__end__"
ACCUMULATING = ("trace", "proposals", "critiques", "rebuttals", "verifications", "errors")


class DebateState(TypedDict, total=False):
    scenario_id: str
    condition: str                      # single_agent | debate_no_verify | robodebate
    verify_gating: bool                 # False for condition (b): failed verification does not trigger a revise
    round: int
    retries: int                        # revisions triggered by a failed verification
    optimal_length: Optional[int]
    length_budget: Optional[int]
    verification_ok: Optional[bool]
    verdict: Optional[dict]
    judge_meta: Optional[dict]
    simulate_verify_failures: int       # stub-only test hook: how many verifications should fail
    trace: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]
    proposals: Annotated[list, operator.add]
    critiques: Annotated[list, operator.add]
    rebuttals: Annotated[list, operator.add]
    verifications: Annotated[list, operator.add]


# --------------------------------------------------------------------------- #
# Stub nodes (Day 2 replaces these)
# --------------------------------------------------------------------------- #
def propose_node(state: DebateState) -> dict:
    return {
        "round": 0,
        "proposals": [{"agent": "efficiency", "round": 0, "stub": True}, {"agent": "safety", "round": 0, "stub": True}],
        "trace": ["propose"],
    }


def critique_node(state: DebateState) -> dict:
    return {"critiques": [{"author": "efficiency", "target": "safety", "stub": True},
                          {"author": "safety", "target": "efficiency", "stub": True}], "trace": ["critique"]}


def rebut_node(state: DebateState) -> dict:
    return {"rebuttals": [{"author": "efficiency", "stub": True}, {"author": "safety", "stub": True}], "trace": ["rebut"]}


def revise_node(state: DebateState) -> dict:
    retried = state.get("verification_ok") is False  # arrived here from a failed verification
    return {
        "round": state.get("round", 0) + 1,
        "retries": state.get("retries", 0) + (1 if retried else 0),
        "proposals": [{"agent": "efficiency", "round": state.get("round", 0) + 1, "stub": True}],
        "trace": ["revise"],
    }


def verify_node(state: DebateState) -> dict:
    failures = state.get("simulate_verify_failures", 0)
    ok = failures <= 0
    return {
        "verification_ok": ok,
        "simulate_verify_failures": max(0, failures - 1),
        "verifications": [{"ok": ok, "stub": True}],
        "trace": ["verify"],
    }


def judge_node(state: DebateState) -> dict:
    return {"verdict": {"winner": "none", "stub": True}, "trace": ["judge"]}


def route_after_verify(state: DebateState) -> str:
    """Failed verification goes back to revise, up to MAX_REVISION_RETRIES times, and only
    when verification gating is on (condition (c)). Otherwise on to the judge."""
    if state.get("verification_ok"):
        return "judge"
    if state.get("verify_gating", True) and state.get("retries", 0) < MAX_REVISION_RETRIES:
        return "revise"
    return "judge"


# --------------------------------------------------------------------------- #
# Topology as data
# --------------------------------------------------------------------------- #
NODES: dict[str, Callable[[DebateState], dict]] = {
    "propose": propose_node, "critique": critique_node, "rebut": rebut_node,
    "revise": revise_node, "verify": verify_node, "judge": judge_node,
}
ENTRY = "propose"
EDGES = [("propose", "critique"), ("critique", "rebut"), ("rebut", "revise"), ("revise", "verify"), ("judge", END)]
CONDITIONAL = {"verify": (route_after_verify, {"revise": "revise", "judge": "judge"})}


def initial_state(scenario_id: str, condition: str = "robodebate", **extra) -> DebateState:
    state: DebateState = {
        "scenario_id": scenario_id, "condition": condition,
        "verify_gating": condition != "debate_no_verify",
        "round": 0, "retries": 0, "verification_ok": None, "verdict": None,
        "trace": [], "errors": [], "proposals": [], "critiques": [], "rebuttals": [], "verifications": [],
    }
    state.update(extra)  # type: ignore[typeddict-item]
    return state


def _merge(state: dict, update: dict) -> None:
    for key, value in update.items():
        if key in ACCUMULATING:
            state[key] = list(state.get(key, [])) + list(value)
        else:
            state[key] = value


def walk(state: DebateState, nodes: Optional[dict] = None, max_steps: int = 50) -> tuple[dict, list[str]]:
    """Run the topology without LangGraph. Returns (final_state, visited_nodes)."""
    nodes = nodes or NODES
    edges = dict(EDGES)
    s: dict = dict(state)
    current, visited = ENTRY, []
    while current != END:
        if len(visited) >= max_steps:
            raise RuntimeError(f"graph did not terminate within {max_steps} steps (visited: {visited})")
        _merge(s, nodes[current](s))  # type: ignore[arg-type]
        visited.append(current)
        if current in CONDITIONAL:
            router, mapping = CONDITIONAL[current]
            current = mapping[router(s)]  # type: ignore[arg-type]
        else:
            current = edges[current]
    return s, visited


# --------------------------------------------------------------------------- #
# LangGraph wiring (imports are lazy so the rest of this module needs no packages)
# --------------------------------------------------------------------------- #
def make_sqlite_checkpointer(path: str):
    """SQLite checkpoint store (resumable runs). Needs `pip install langgraph-checkpoint-sqlite`."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def build_graph(nodes: Optional[dict] = None, checkpointer: Any = None):
    from langgraph.graph import END as LG_END
    from langgraph.graph import START, StateGraph

    nodes = nodes or NODES
    builder = StateGraph(DebateState)
    for name, fn in nodes.items():
        builder.add_node(name, fn)
    builder.add_edge(START, ENTRY)
    for src, dst in EDGES:
        builder.add_edge(src, LG_END if dst == END else dst)
    for src, (router, mapping) in CONDITIONAL.items():
        builder.add_conditional_edges(src, router, mapping)
    return builder.compile(checkpointer=checkpointer)


def run_graph(state: DebateState, run_id: str, checkpoint_path: Optional[str] = None, nodes: Optional[dict] = None) -> dict:
    """Run through LangGraph, checkpointing to SQLite after every step when a path is given."""
    saver = make_sqlite_checkpointer(checkpoint_path) if checkpoint_path else None
    try:
        graph = build_graph(nodes, checkpointer=saver)
        return graph.invoke(state, {"configurable": {"thread_id": run_id}})
    finally:
        if saver is not None:
            saver.conn.close()
