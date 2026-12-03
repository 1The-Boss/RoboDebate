# RoboDebate: Contracts (frozen at Hour 0)

This file and `shared/schemas.py` are the single source of truth between **Person A (backend)** and **Person B (agents)**. If the two disagree, `schemas.py` wins, then fix this file.

| | Owns | Folders |
|---|---|---|
| **Person A** | grids, planners, verifier, MCP server, evaluation, plots | `backend/`, `evaluation/` |
| **Person B** | LLM wrapper, agents, LangGraph debate, judge, logging, demo | `agents/`, `demo/` |
| **Both** | contracts, README | `shared/`, `contracts.md`, `README.md` |

---

## 1. Global conventions

| Topic | Decision |
|---|---|
| Grid | `list[list[int]]`, `0` = free, `1` = obstacle |
| Coordinates | `[row, col]`, 0-indexed, row 0 at the top |
| Movement | **4-connected** (up, down, left, right). No diagonals, no corner cutting |
| Path | list of `[row, col]` cells, **start and goal included**. `length = len(path) - 1` (number of moves) |
| Clearance | Euclidean distance (in cells) from a cell to the nearest obstacle cell, via `scipy.ndimage.distance_transform_edt` on the free mask. Obstacle cells have clearance 0. The grid border is **not** an obstacle. If a grid has no obstacles, clearance is `max(rows, cols)` |
| Safety margin | `SAFETY_MARGIN = 2.0` cells. A cell with clearance below this is "unsafe" |
| A* cost | Unit cost per move, so `cost == length` |
| Dijkstra cost | Cost of entering cell `c` is `1 + lam / (clearance(c) + CLEARANCE_EPS)`, summed over entered cells (the start cell is not entered). `CLEARANCE_EPS = 0.5` |
| Verifier cost | `weighted_cost` always uses the canonical `DEFAULT_LAMBDA = 4.0`, so costs are comparable across agents |
| Defaults | 20 x 20 grid, density 0.05, `MAX_REVISION_RETRIES = 2`, debate length budget ratio 1.15 |
| Layout | Random obstacles at `density`, **plus** full-height gated walls on grids of at least 8 x 10: each wall has a narrow gap (1 cell) near the straight start-to-goal line and a wide gap (5 cells) well away from it. Shortest paths squeeze through narrow gaps; safer paths detour through wide gaps. Start and goal each get a free zone of radius `ENDPOINT_CLEAR_RADIUS = 2` |
| Clearance metrics | Computed over the path's **interior** cells (start and goal excluded, since the agent cannot choose them). Clearance values are `1, 1.41, 2, 2.24, ...`, so any margin between 1.42 and 2.0 behaves like 2.0 |
| Determinism | Same `(seed, rows, cols, density)` must always give the identical grid. Use `numpy.random.default_rng(seed)` |
| Solvability | The scenario generator guarantees at least one valid start-to-goal path |
| Start and goal | Always on free cells, start != goal. Default: start `[0, 0]`, goal `[rows-1, cols-1]`, both forced free |
| Result ids | `res_<kind>_<4+ digit counter>`, kind in `astar`, `dijkstra`, `verify`, `compare` (e.g. `res_verify_0012`). Regex in `schemas.RESULT_ID_PATTERN` |

All the constants above live in `shared/schemas.py`. Import them; never hardcode.

---

## 2. Scenario

```json
{
  "scenario_id": "s17-20x20-d5",
  "seed": 17,
  "rows": 20,
  "cols": 20,
  "density": 0.05,
  "grid": [[0, 0, 1, "..."], "..."],
  "start": [0, 0],
  "goal": [19, 19]
}
```

`scenario_id` format: `s{seed}-{rows}x{cols}-d{round(density*100)}`.

**Deviation from the Hour-0 sketch:** tools take `scenario_id` instead of a bare `seed`, because the same seed can be used at different sizes and densities. `get_scenario` is the entry point that creates and registers a scenario; every other tool looks one up.

---

## 3. MCP tools (served by `backend/mcp_server.py`, owned by A)

All tools return JSON-serializable dicts. Any tool may return a `ToolError` instead (section 4). Every successful result is stored server-side under its `result_id` so it can be looked up later.

### 3.1 `get_scenario(seed, rows=20, cols=20, density=0.05) -> Scenario`

Generates (deterministically), registers and returns the scenario.

### 3.2 `plan_astar(scenario_id, heuristic_weight=1.0) -> PlannerResult`

- `heuristic_weight >= 1.0`. `1.0` is optimal A*; larger is greedier and faster but may be suboptimal.
- Heuristic: Manhattan distance times `heuristic_weight`.

```json
{
  "result_id": "res_astar_0001",
  "tool": "plan_astar",
  "scenario_id": "s17-20x20-d5",
  "params": {"heuristic_weight": 1.0},
  "found": true,
  "path": [[0, 0], [1, 0], "..."],
  "length": 38,
  "cost": 38.0,
  "nodes_expanded": 214,
  "within_budget": null
}
```

### 3.3 `plan_dijkstra(scenario_id, lam, length_budget=None) -> PlannerResult`

- `lam >= 0`. `lam = 0` degenerates to plain shortest path.
- Runs Dijkstra on the clearance-penalised cost map (section 1).
- `length_budget` (optional int, max allowed moves) is **not enforced by the search**. The result sets `within_budget` to `true` or `false` so the agent can lower `lam` and call again.

```json
{
  "result_id": "res_dijkstra_0002",
  "tool": "plan_dijkstra",
  "scenario_id": "s17-20x20-d5",
  "params": {"lam": 4.0, "length_budget": 46},
  "found": true,
  "path": [[0, 0], [0, 1], "..."],
  "length": 44,
  "cost": 71.3,
  "nodes_expanded": 391,
  "within_budget": true
}
```

If no path exists: `found: false`, `path: []`, `length: 0`.

### 3.4 `verify_path(scenario_id, path) -> VerifyResult`

Never errors on a bad path. A bad path returns `valid: false`. Hard violations (any makes `valid` false): path does not start at start or end at goal (`bad_endpoint`), a cell is out of bounds, a cell is an obstacle, or consecutive cells are not 4-adjacent (`non_adjacent_step`).

```json
{
  "result_id": "res_verify_0003",
  "scenario_id": "s17-20x20-d5",
  "valid": true,
  "collisions": [],
  "violations": [],
  "first_violation_cell": null,
  "length": 44,
  "optimal_length": 38,
  "length_ratio_vs_optimal": 1.158,
  "weighted_cost": 96.2,
  "min_clearance": 2.0,
  "mean_clearance": 3.4,
  "meets_margin": true,
  "cells_below_margin": 0,
  "first_low_clearance_cell": null
}
```

Two kinds of "violation cell", kept separate on purpose:
- `first_violation_cell`: first **hard** violation (invalid path).
- `first_low_clearance_cell`: first **soft** violation (clearance below `SAFETY_MARGIN`). This is the cell safety critiques cite against the efficiency path.

For an invalid path, `length_ratio_vs_optimal` is `null`. Other metrics are best effort.

### 3.5 `compare_paths(scenario_id, path_a, path_b) -> CompareResult`

Verifies both paths internally (creating two `verify` results, referenced by `a_verify_ref` and `b_verify_ref`) and returns `shorter` (fewer moves), `safer` (higher `min_clearance`; on a tie, fewer `cells_below_margin`), each `"a"`, `"b"` or `"tie"`, plus deltas `length_delta`, `min_clearance_delta`, `weighted_cost_delta` (all `a - b`).

### 3.6 `get_result(result_id) -> PlannerResult | VerifyResult | CompareResult`

**Addition to the Hour-0 sketch.** Returns a stored result. B needs this for the judge's number checker and the evidence gate (does this id exist, and does the claimed number match?).

---

## 4. Errors

```json
{"error": {"code": "SCENARIO_NOT_FOUND", "message": "No scenario s99-20x20-d5. Call get_scenario first."}}
```

Codes: `SCENARIO_NOT_FOUND`, `RESULT_NOT_FOUND`, `INVALID_ARGUMENT` (e.g. `lam < 0`), `INTERNAL`.

---

## 5. Agent messages (produced by B, schemas in `shared/schemas.py`)

| Message | Key fields | Notes |
|---|---|---|
| `Proposal` | `agent`, `round`, `planner_result_ref`, `verify_result_ref`, `path`, `params`, `justification`, `claimed_metrics` | `path` must equal the planner result's path (the graph checks). `round` 0 = initial, 1+ = revisions. `verify_result_ref` is filled by the graph, not the LLM |
| `Critique` | `author`, `target`, `round`, `claims[]`, `evidence_status` | Each `Claim` has `text`, optional `metric`, `value`, and `tool_result_ref`. The graph's **evidence gate** sets `evidence_status`; never trust the LLM for it. Claims without a valid, existing ref are `unverified` and carry no weight |
| `Rebuttal` | `author`, `target`, `round`, `responses[]`, `will_revise`, `revision_hint` | Each `RebuttalPoint` answers one claim by index: `concede`, `partially_concede` or `dispute` |
| `JudgeVerdict` | `winner`, `chosen_verify_ref`, `disqualified`, `scores`, `rationale`, `quoted_numbers[]` | `winner` is `efficiency`, `safety`, `hybrid` or `none`. `quoted_numbers` lists every number the judge cites (`field`, `value`, `tool_result_ref`) so the checker compares structured data, not regex matches |

Evidence gate rule (implemented by B):
1. Claim has `tool_result_ref`, and `get_result` returns it, and (if `metric` and `value` are given) the value matches the stored result within tolerance `1e-6` for integers or `0.05` for floats: **verified**.
2. Anything else: **unverified**, logged, zero weight in the judge's input.

Judge number-check rule (implemented by B): every `QuotedNumber.value` must match `get_result(tool_result_ref)[field]` within tolerance. On mismatch the judge is retried once with the mismatches listed; after that the verdict is flagged `error` in the log.

### Message flow and where ids come from

```
Round 0: each agent calls plan_*  ->  planner_result_ref
         graph calls verify_path  ->  verify_result_ref   (Proposal complete)
Critique: agent cites verify_result_refs of the OPPONENT's proposal as evidence
Rebuttal: agent may call tools again; cites any result ids
Revise:   new Proposal (round + 1), new plan_* and verify calls
Judge:    receives proposals, verified metrics, gated critiques, rubric.json
```

---

## 6. Run interface (the seam between agents and evaluation)

B exposes one function; A's evaluation harness calls it:

```python
# agents/runner.py  (owned by B)
def run_debate(scenario_id: str, condition: RunCondition, **runtime_options) -> RunResult: ...
```

- `RunCondition`: `single_agent` (a), `debate_no_verify` (b), `robodebate` (c).
- The single-agent condition uses `agents.baseline`; both debate conditions use the debate graph, with evidence gating and verification retries disabled only for (b).
- The runner **always** verifies the final path with `verify_path` itself, so `final_verify_ref` is trustworthy regardless of condition. In condition (b), agents just do not get the evidence gate or verifier-driven retries.
- `llm_calls` counts every response obtained from the model, including parse retries. A cache hit counts the calls the original answer needed, so cached reruns report the same number. Rate-limit and timeout retries are not counted because they produced no answer. `tool_calls` counts MCP calls made by agents (not the runner's final verification or the tool loop's internal `path_ref` lookups).
- A writes one `EvalRow` per run to `evaluation/results/<timestamp>.csv`.

---

## 7. Logging

B writes one JSON-lines file per run, `logs/<run_id>.jsonl`, one `LogEvent` per line (`run_id`, `seq`, `ts`, `node`, `kind`, `payload`). `kind` is one of `message`, `tool_call`, `tool_result`, `gate`, `verdict`, `error`. `RunResult.log_path` points to it. LangGraph's SQLite checkpoints go to `logs/checkpoints.sqlite`.

---

## 8. Repo layout

```
robodebate/
├── contracts.md
├── README.md
├── requirements.txt
├── .env.example               # LLM_BASE_URL, LLM_MODEL, LLM_API_KEY (never commit .env)
├── .gitignore                 # .env, logs/, __pycache__/, evaluation/results/
├── shared/                    # BOTH (changes need both OKs)
│   ├── __init__.py
│   ├── constants.py           # no third-party imports; schemas.py re-exports these
│   ├── schemas.py
│   └── tests/test_schemas.py
├── backend/                   # A
│   ├── scenario.py
│   ├── planners.py
│   ├── verifier.py
│   ├── store.py               # result_id counter + stored results
│   ├── tools.py               # tool logic (plain functions, testable without MCP)
│   ├── mcp_server.py          # thin FastMCP wrapper around tools.py
│   ├── stub_server.py         # canned responses for B (one scenario, s21-20x20-d5)
│   ├── plotting.py
│   └── tests/
├── agents/                    # B
│   ├── config.py
│   ├── llm.py                 # wrapper: JSON output, validation, retry, cache, call counter
│   ├── prompts/
│   ├── mcp_client.py
│   ├── nodes.py
│   ├── graph.py
│   ├── gate.py                # evidence gate and judge number checker
│   ├── judge.py
│   ├── rubric.json
│   ├── logging_utils.py
│   ├── runner.py              # run_debate()
│   └── tests/
├── evaluation/                # A
│   ├── run_eval.py
│   ├── aggregate.py
│   └── results/
├── demo/                      # B
│   └── app.py
└── logs/
```

---

## 9. Git rules

- **Branches:** `main` plus short-lived branches `a/<topic>` and `b/<topic>` (e.g. `a/verifier`, `b/judge`). No direct commits to `main`.
- **Merge cadence:** merge to `main` at the **end of each day** (agree a time, e.g. 8 pm), plus whenever a contract-affecting piece lands (stub server, real MCP server). Tag the merges `day1`, `day2`, `day3`.
- **Pull requests:** keep them small. The other person skims and approves. Fixes to your own folder can be merged after a quick look; anything under `shared/` or `contracts.md` **requires the other person's approval**.
- **Rebase** your branch on `main` before merging. No force-push to `main`.
- **Stay in your lane:** do not edit the other person's folder. Ask them, or open a PR they review.
- **Secrets:** API keys only in `.env`. Commit `.env.example`, never `.env`.
- **Bug reports** always include the `scenario_id` and the `run_id` or result ids.
- **Tests:** pytest must pass before merging to `main`.

---

## 10. Change process

1. Message the other person with what you want to change and why.
2. Edit `shared/schemas.py` and `contracts.md` **in the same PR**.
3. Other person approves. Both pull `main` immediately.
4. If a change would break the other person's code, the author fixes or stubs the breakage in the same PR when possible.

---

## 11. Hour-0 checklist

- [ ] Both read this file and `schemas.py` and agree on every table in section 1
- [ ] Repo created with the layout above, `shared/` committed to `main`
- [ ] `.env.example` and `.gitignore` committed
- [ ] A starts `backend/stub_server.py` (hardcoded responses matching section 3), target within 2 hours
- [ ] B starts `agents/llm.py` and tests the LLM provider with one structured call
- [ ] Agree the end-of-day merge time
- [ ] Decide the LLM provider (Gemini 2.5 Flash free tier is the default) and put the model name in `.env.example`

---

## 12. Implementation notes (added once the backend landed)

- **Where things are:** `backend/tools.py` holds the tool logic, `backend/mcp_server.py` registers it with FastMCP (`python -m backend.mcp_server`, or `fastmcp dev backend/mcp_server.py` to inspect), `backend/stub_server.py` serves canned data. All three return the shapes in section 3.
- **Stub (for B):** one canned scenario, `s21-20x20-d5`. `get_scenario` returns it whatever arguments you pass. The efficient path is 38 moves with 19 cells below the margin; the safe path (`plan_dijkstra` with `lam > 0`) is 40 moves with 4. `verify_path` only recognises those two paths and returns `INVALID_ARGUMENT` for anything else. `backend/tests/test_stub.py` checks the stub against the real backend, so the two cannot drift apart.
- **`meets_margin` is usually false.** With obstacles this dense, almost no full path stays 2 cells clear of everything. Agents should argue with `min_clearance` and `cells_below_margin` (and `first_low_clearance_cell`), not with `meets_margin`.
- **Typical numbers** over 60 seeds at the defaults: A* path has about 19 unsafe cells; Dijkstra with `lam = 16` has about 7, at about 1% more length (max about +10%). `lam` between 1 and 32 is the useful range; above that the path barely changes.
- **A* tie-breaking matters.** Many equal-length shortest paths exist, so A* returns one arbitrary shortest path. That is realistic for an "efficiency" agent, and it is why a safer path of the same length is often available.
- **Cost of a call:** one scenario's planners run in milliseconds, so evaluation cost is dominated by LLM calls.
- **Tests:** `pytest`. The Pydantic-dependent tests skip themselves if pydantic is not installed.

---

## 13. Agent-layer notes

- **LLM wrapper** (`agents/llm.py`): any OpenAI-compatible endpoint. JSON mode is `LLM_JSON_MODE` (`json_object` default; `json_schema` or `none` if the provider objects). Replies are validated, invalid ones are re-asked with the error fed back (up to `LLM_MAX_PARSE_RETRIES`), identical prompts are served from `.llm_cache/`, and `LLM_MIN_INTERVAL_S` spaces requests for free-tier rate limits. Counting rule: section 6.
- **Agents never type paths.** `agents/tool_loop.py` forces `scenario_id` into every tool call, lets agents pass `path_ref` / `path_a_ref` / `path_b_ref` (a planner `result_id`) instead of coordinates, and hides raw paths from the model. The final `Proposal.path` is copied from the planner result the agent cites, and `Proposal.params` is the planner result's own params.
- **Agent-side messages** (`agents/messages.py`) are pydantic-free internal shapes and validators. Shared contracts stay in `shared/schemas.py`; the runner returns the shared `RunResult`.
- **Baseline** (`agents/baseline.py`, condition (a)): one agent, up to 6 steps, tools but no debate. Failures are recorded in `RunResult.error` with an empty path, which the runner verifies as invalid.
- **Debate** (`agents/debate.py`, `agents/nodes.py`, conditions (b) and (c)): efficiency and safety agents propose, critique, rebut, revise, verify, then the judge scores eligible paths. The evidence gate and judge number checker are implemented in `agents/gate.py` and `agents/judge.py`.
- **Graph** (`agents/graph.py`): shared routing for the real debate nodes and stub tests. `walk()` runs without LangGraph; LangGraph can run the same topology and optionally checkpoint to SQLite.
- **Tool backends:** `TOOL_BACKEND=mcp` (real server over stdio), `inprocess` (same functions, no subprocess), `stub` (canned scenario `s21-20x20-d5` only).
- **Evaluation and demo:** `evaluation/run_eval.py` runs resumable paired scenarios; `evaluation/aggregate.py` summarizes results and can update the README results block. `agents/transcript.py` renders logs, and `demo/app.py` runs live scenarios or replays saved logs.
- **Test doubles:** fake LLMs are confined to tests. `scripts/run_baseline.py` and `evaluation/run_eval.py` build the real OpenAI-compatible client from `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`.
- **Scripts:** `scripts/smoke_llm.py` makes a live provider request; `scripts/smoke_mcp.py` exercises tools over real MCP; `scripts/run_baseline.py --seed 21 --tools inprocess --condition robodebate` runs one debate scenario.