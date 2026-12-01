"""RoboDebate shared contracts. FROZEN at Hour 0.

Both people import from here. Any change needs both people's OK and a matching
update to contracts.md (see "Change process" there).

Conventions (details in contracts.md):
  * Grid: list[list[int]], 0 = free, 1 = obstacle. Coordinates are [row, col], 0-indexed.
  * Movement: 4-connected (up/down/left/right). No diagonals.
  * A path is a list of [row, col] cells, start and goal included.
  * Every tool result carries a `result_id`. Agents cite these ids as evidence.
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

# --------------------------------------------------------------------------- #
# Constants (single source of truth; backend and agents both import these)
# --------------------------------------------------------------------------- #
GRID_FREE = 0
GRID_OBSTACLE = 1
CONNECTIVITY = 4

SAFETY_MARGIN = 2.0      # cells; clearance below this counts as "unsafe"
CLEARANCE_EPS = 0.5      # avoids divide-by-zero in the penalised cost
DEFAULT_LAMBDA = 4.0     # canonical lambda used by the verifier's weighted_cost
DEFAULT_ROWS = 20
DEFAULT_COLS = 20
DEFAULT_DENSITY = 0.25
MAX_REVISION_RETRIES = 2

# res_<kind>_<counter>, e.g. res_verify_0012
RESULT_ID_PATTERN = r"^res_(astar|dijkstra|verify|compare)_\d{4,}$"
_RESULT_ID_RE = re.compile(RESULT_ID_PATTERN)


# A string that must look like a tool result id; validated automatically wherever used.
ResultId = Annotated[str, StringConstraints(pattern=RESULT_ID_PATTERN)]


def is_result_id(value: object) -> bool:
    """True if `value` looks like a tool result id."""
    return isinstance(value, str) and _RESULT_ID_RE.match(value) is not None


# --------------------------------------------------------------------------- #
# Basic types
# --------------------------------------------------------------------------- #
Cell = tuple[int, int]        # (row, col); JSON form is [row, col]
GridPath = list[Cell]         # ordered cells, start..goal inclusive


class Contract(BaseModel):
    """Base class: unknown fields are rejected so typos fail loudly."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# Scenario
# --------------------------------------------------------------------------- #
class Scenario(Contract):
    scenario_id: str                       # e.g. "s17-20x20-d25"
    seed: int
    rows: int = Field(ge=3)
    cols: int = Field(ge=3)
    density: float = Field(ge=0.0, lt=1.0)
    grid: list[list[int]]
    start: Cell
    goal: Cell

    @model_validator(mode="after")
    def _check_grid(self) -> "Scenario":
        if len(self.grid) != self.rows or any(len(r) != self.cols for r in self.grid):
            raise ValueError("grid shape does not match rows x cols")
        if any(v not in (GRID_FREE, GRID_OBSTACLE) for r in self.grid for v in r):
            raise ValueError("grid values must be 0 (free) or 1 (obstacle)")
        for name, (r, c) in (("start", self.start), ("goal", self.goal)):
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError(f"{name} is out of bounds")
            if self.grid[r][c] != GRID_FREE:
                raise ValueError(f"{name} must be on a free cell")
        if self.start == self.goal:
            raise ValueError("start and goal must differ")
        return self


# --------------------------------------------------------------------------- #
# MCP tool results
# --------------------------------------------------------------------------- #
class PlannerResult(Contract):
    """Return shape of plan_astar and plan_dijkstra."""

    result_id: ResultId
    tool: Literal["plan_astar", "plan_dijkstra"]
    scenario_id: str
    params: dict[str, Optional[float]]     # e.g. {"heuristic_weight": 1.0} or {"lam": 4.0, "length_budget": 30}
    found: bool
    path: list[Cell]                       # empty if found == False
    length: int                            # number of moves (len(path) - 1), 0 if not found
    cost: float                            # cost under THIS planner's own cost map
    nodes_expanded: int
    within_budget: Optional[bool] = None   # only set when a length_budget was passed



class Violation(Contract):
    type: Literal["out_of_bounds", "obstacle", "non_adjacent_step", "bad_endpoint"]
    cell: Cell
    step_index: int = Field(ge=0)


class VerifyResult(Contract):
    """Return shape of verify_path. Always returned, even for invalid paths."""

    result_id: ResultId
    scenario_id: str
    valid: bool                                  # no hard violations at all
    collisions: list[Cell]                       # obstacle / out-of-bounds cells on the path
    violations: list[Violation]                  # every hard violation, in path order
    first_violation_cell: Optional[Cell] = None  # first HARD violation, None if valid
    length: int                                  # number of moves
    optimal_length: int                          # shortest possible (unit-cost A*), for ratios
    length_ratio_vs_optimal: Optional[float]     # length / optimal_length, None if path is invalid
    weighted_cost: float                         # sum of (1 + DEFAULT_LAMBDA/(clearance+EPS)) over entered cells
    min_clearance: float                         # cells; 0.0 if the path touches an obstacle
    mean_clearance: float
    meets_margin: bool                           # min_clearance >= SAFETY_MARGIN
    cells_below_margin: int
    first_low_clearance_cell: Optional[Cell] = None  # first SOFT violation (clearance < SAFETY_MARGIN)



class CompareResult(Contract):
    """Return shape of compare_paths. Creates two verify results internally."""

    result_id: ResultId
    scenario_id: str
    a_verify_ref: ResultId
    b_verify_ref: ResultId
    shorter: Literal["a", "b", "tie"]
    safer: Literal["a", "b", "tie"]
    length_delta: int                      # a.length - b.length
    min_clearance_delta: float             # a.min_clearance - b.min_clearance
    weighted_cost_delta: float             # a.weighted_cost - b.weighted_cost



class ToolErrorBody(Contract):
    code: Literal["SCENARIO_NOT_FOUND", "RESULT_NOT_FOUND", "INVALID_ARGUMENT", "INTERNAL"]
    message: str


class ToolError(Contract):
    """Any tool may return this instead of its normal result."""

    error: ToolErrorBody


# --------------------------------------------------------------------------- #
# Agent messages (what the LLM agents and judge produce)
# --------------------------------------------------------------------------- #
class AgentRole(str, Enum):
    efficiency = "efficiency"
    safety = "safety"
    single = "single"          # the single-agent baseline


class Proposal(Contract):
    """An agent's proposed path. round 0 = initial; 1.. = revisions."""

    agent: AgentRole
    round: int = Field(ge=0)
    planner_result_ref: ResultId                    # the plan_* result this path came from
    verify_result_ref: Optional[ResultId] = None    # filled in by the graph after verification
    path: list[Cell]                           # must equal the planner result's path (graph checks)
    params: dict[str, Optional[float]]         # parameters the agent chose
    justification: str = Field(min_length=10)  # why these parameters
    claimed_metrics: dict[str, float] = Field(default_factory=dict)  # numbers the agent states



class Claim(Contract):
    """One checkable statement inside a critique."""

    text: str = Field(min_length=5)
    metric: Optional[Literal[
        "length", "optimal_length", "length_ratio_vs_optimal", "weighted_cost",
        "min_clearance", "mean_clearance", "cells_below_margin", "nodes_expanded",
    ]] = None
    value: Optional[float] = None              # the number the claim relies on
    tool_result_ref: Optional[ResultId] = None      # evidence; missing => claim is "unverified"



class Critique(Contract):
    author: AgentRole
    target: AgentRole
    round: int = Field(ge=0)
    claims: list[Claim] = Field(min_length=1)
    # Set by the graph's evidence gate, never trusted from the LLM:
    evidence_status: Literal["verified", "unverified"] = "unverified"


class RebuttalPoint(Contract):
    claim_index: int = Field(ge=0)             # index into the critique's claims
    stance: Literal["concede", "partially_concede", "dispute"]
    text: str = Field(min_length=5)
    tool_result_ref: Optional[ResultId] = None



class Rebuttal(Contract):
    author: AgentRole
    target: AgentRole
    round: int = Field(ge=0)
    responses: list[RebuttalPoint] = Field(min_length=1)
    will_revise: bool = False
    revision_hint: Optional[str] = None        # e.g. "lower lam to 2.0 to cut length"


class QuotedNumber(Contract):
    """A number the judge quotes in its rationale; the checker compares it to the verifier."""

    label: str                                 # e.g. "safety min_clearance"
    field: str                                 # VerifyResult field name, e.g. "min_clearance"
    value: float
    tool_result_ref: ResultId



class JudgeVerdict(Contract):
    winner: Literal["efficiency", "safety", "hybrid", "none"]
    chosen_verify_ref: Optional[ResultId] = None
    disqualified: list[AgentRole] = Field(default_factory=list)
    scores: dict[str, dict[str, float]]        # {"efficiency": {"validity": 10, ...}, "safety": {...}}
    rationale: str = Field(min_length=20)
    quoted_numbers: list[QuotedNumber] = Field(default_factory=list)


    @model_validator(mode="after")
    def _winner_needs_evidence(self) -> "JudgeVerdict":
        if self.winner != "none" and self.chosen_verify_ref is None:
            raise ValueError("chosen_verify_ref is required when a winner is declared")
        return self


# --------------------------------------------------------------------------- #
# Run interface: the seam between agents/ (B) and evaluation/ (A)
# --------------------------------------------------------------------------- #
class RunCondition(str, Enum):
    single_agent = "single_agent"              # (a) baseline
    debate_no_verify = "debate_no_verify"      # (b) debate, evidence gate and verifier retries off
    robodebate = "robodebate"                  # (c) full system


class RunResult(Contract):
    """Returned by agents.run_debate(scenario_id, condition). One per run."""

    run_id: str
    scenario_id: str
    condition: RunCondition
    final_path: list[Cell]
    final_verify_ref: Optional[ResultId] = None     # the verify result for final_path (always verified by the runner)
    winner: Optional[str] = None
    llm_calls: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    log_path: str
    error: Optional[str] = None



class EvalRow(Contract):
    """One CSV row written by evaluation/run_eval.py (A)."""

    scenario_id: str
    seed: int
    condition: RunCondition
    valid: bool
    collisions: int
    length_ratio_vs_optimal: Optional[float]
    min_clearance: float
    weighted_cost: float
    llm_calls: int
    tool_calls: int


# --------------------------------------------------------------------------- #
# Log events (JSON log written by agents/, read by the transcript renderer)
# --------------------------------------------------------------------------- #
class LogEvent(Contract):
    run_id: str
    seq: int = Field(ge=0)
    ts: str                                    # ISO 8601 UTC
    node: str                                  # graph node name
    kind: Literal["message", "tool_call", "tool_result", "gate", "verdict", "error"]
    payload: dict


__all__ = [
    "GRID_FREE", "GRID_OBSTACLE", "CONNECTIVITY", "SAFETY_MARGIN", "CLEARANCE_EPS",
    "DEFAULT_LAMBDA", "DEFAULT_ROWS", "DEFAULT_COLS", "DEFAULT_DENSITY",
    "MAX_REVISION_RETRIES", "RESULT_ID_PATTERN", "ResultId", "is_result_id",
    "Cell", "GridPath", "Scenario", "PlannerResult", "Violation", "VerifyResult",
    "CompareResult", "ToolErrorBody", "ToolError", "AgentRole", "Proposal", "Claim",
    "Critique", "RebuttalPoint", "Rebuttal", "QuotedNumber", "JudgeVerdict",
    "RunCondition", "RunResult", "EvalRow", "LogEvent",
]