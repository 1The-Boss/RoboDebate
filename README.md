# RoboDebate

Multi-agent debate for grid robot navigation, with Python-verified claims. An Efficiency
agent (A*) and a Safety agent (Dijkstra on a clearance-penalised map) propose paths, critique
each other using verifier evidence, and an LLM judge picks the winner against a fixed rubric.
Agents reach the grid only through MCP tools, so a path cannot be invented.

Start with [contracts.md](contracts.md), the source of truth for formats, tools, messages, and git rules.

## Setup

In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` in the local `.env` file or environment.
The default completion cap is 1,024 tokens; set `LLM_MAX_TOKENS` to adjust it for your provider.
Run logging is enabled by default and creates `LOG_DIR` as needed. Set `LOG_ENABLED=false` and restart the app to run without writing log files; live results still display, while animated replays remain available only for logs that already exist.
Never overwrite an existing `.env` when setting up; never commit it or real credentials.
The tests use deterministic fake LLMs, while the smoke test, baseline, evaluation, and live demo use the configured provider.

## Try it

```powershell
pytest
python scripts\smoke_mcp.py
python scripts\smoke_llm.py
python scripts\run_baseline.py --seed 21 --tools inprocess --condition robodebate
npx @modelcontextprotocol/inspector python -u -m backend.mcp_server
python -m evaluation.run_eval --n 5 --tools inprocess
python -m evaluation.aggregate evaluation\results\eval.csv --readme README.md
python -m evaluation.run_eval --n 20 --tools inprocess
python -m evaluation.aggregate evaluation\results\eval.csv --readme README.md
python -m streamlit run demo\app.py
```

The evaluation commands make live LLM calls and consume provider quota. The `--n 20` run resumes the earlier `--n 5` results.
The Animated replay tab visualizes saved debates; export a standalone replay with `python -m demo.replay logs\RUN.jsonl --out replay.html`, replacing `RUN.jsonl` with a saved debate log filename.

## Layout

| Folder | Owner | Contents |
|---|---|---|
| `shared/` | both | constants and Pydantic contracts |
| `backend/` | A | scenarios, planners, verifier, MCP server, stub server, plots |
| `agents/` | B | LLM wrapper, tool loop, baseline, debate graph, judge, logging, runner |
| `scripts/` | both | smoke checks and command-line runners |
| `evaluation/` | A | seeded evaluation harness |
| `demo/` | B | Streamlit or notebook demo |

## Status

- [x] Day 1: scenario generator, planners, verifier, MCP server, stub server, LLM wrapper, single-agent baseline, graph skeleton
- [x] Day 2: debate agents, evidence gate, judge with number checker, logging of the full debate
- [x] Day 3 code: evaluation, aggregation, transcript renderer, demo
- [ ] Day 3 run: live evaluation and write-up

## Results

<!-- RESULTS:START -->
_Run the evaluation, then `python -m evaluation.aggregate evaluation/results/eval.csv --readme README.md` fills this in._
<!-- RESULTS:END -->

## Planners and the trained selector

Five planner families are available as tools: `plan_astar`, `plan_dijkstra`, `plan_floyd_warshall`, `plan_prm`
and `plan_rrt` (`backend/planners.py`, `backend/planners_extra.py`). Floyd-Warshall returns the same optimal cost
as Dijkstra (it is all-pairs, so slower); PRM and RRT are sampling-based, reproducible (seeded) and not optimal.

`recommend_planner` asks a model trained on generated maps which planner it expects to score best on this map
(`backend/learned.py`). It is advice, not evidence: no path, and the chosen planner's path must still be verified.

    python -m scripts.train_planner_model --n-train 800 --n-test 300     # re-run the same command to resume

Training uses disjoint train/test seed ranges and writes `models/planner_selector.npz` and `models/REPORT.md`
(held-out results). The model only covers the default map type (20x20, 5% obstacles); on other maps the tool
says so and falls back to the exact budget-constrained Dijkstra. Set `LENGTH_BUDGET_RATIO` in `.env` to change the budget.
