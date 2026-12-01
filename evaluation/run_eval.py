"""Seeded evaluation harness (owned by A). Runs N scenarios x 3 conditions, one CSV row per run.

    python -m evaluation.run_eval --n 20 --tools inprocess
    python -m evaluation.run_eval --n 30 --start-seed 100 --conditions single_agent robodebate

Rows are appended as they finish and the run RESUMES: rerun the same command after a crash or a
rate-limit stop and finished (scenario, condition) pairs are skipped. Scenarios are interleaved
(all conditions for seed 0, then seed 1, ...) so a partial run is still a fair paired comparison.
Final-path metrics always come from the runner's own verification (RunResult.final_verify_ref).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Callable, Iterable, Optional

CONDITIONS = ("single_agent", "debate_no_verify", "robodebate")
# EvalRow fields (shared/schemas.py) first, then extras
FIELDS = ["scenario_id", "seed", "condition", "valid", "collisions", "length_ratio_vs_optimal", "min_clearance",
          "weighted_cost", "llm_calls", "tool_calls", "cells_below_margin", "length", "run_id", "error"]


def make_scenario_ids(start_seed: int, n: int, rows: int = 20, cols: int = 20, density: float = 0.05) -> list[str]:
    return [f"s{seed}-{rows}x{cols}-d{round(density * 100)}" for seed in range(start_seed, start_seed + n)]


def seed_of(scenario_id: str) -> int:
    return int(scenario_id[1:].split("-", 1)[0])


def load_done(path: os.PathLike | str) -> set[tuple[str, str]]:
    p = Path(path)
    if not p.exists():
        return set()
    with open(p, newline="", encoding="utf-8") as fh:
        return {(r["scenario_id"], r["condition"]) for r in csv.DictReader(fh)}


def metrics_row(scenario_id: str, condition: str, result, tools) -> dict:
    """Build one CSV row from a RunResult-like object (needs final_verify_ref, llm_calls, tool_calls, error, run_id)."""
    ref = getattr(result, "final_verify_ref", None)
    v = tools.call("get_result", {"result_id": ref}) if ref else {}
    if "error" in v:
        v = {}
    return {
        "scenario_id": scenario_id, "seed": seed_of(scenario_id), "condition": condition,
        "valid": bool(v.get("valid", False)),
        "collisions": len(v.get("collisions", [])),
        "length_ratio_vs_optimal": v.get("length_ratio_vs_optimal"),
        "min_clearance": v.get("min_clearance", 0.0),
        "weighted_cost": v.get("weighted_cost", 0.0),
        "llm_calls": getattr(result, "llm_calls", 0), "tool_calls": getattr(result, "tool_calls", 0),
        "cells_below_margin": v.get("cells_below_margin"), "length": v.get("length"),
        "run_id": getattr(result, "run_id", ""), "error": getattr(result, "error", None) or "",
    }


def failure_row(scenario_id: str, condition: str, exc: BaseException) -> dict:
    """A run that crashed counts as an invalid run, so crashes cannot silently flatter a condition."""
    return {"scenario_id": scenario_id, "seed": seed_of(scenario_id), "condition": condition, "valid": False,
            "collisions": 0, "length_ratio_vs_optimal": None, "min_clearance": 0.0, "weighted_cost": 0.0,
            "llm_calls": 0, "tool_calls": 0, "cells_below_margin": None, "length": None, "run_id": "",
            "error": f"{type(exc).__name__}: {exc}"}


def run_eval(*, run_fn: Callable[[str, str], object], tools, scenario_ids: Iterable[str], conditions: Iterable[str],
             out_path: os.PathLike | str, resume: bool = True, progress: Callable[[str], None] = print) -> list[dict]:
    """Run every (scenario, condition) pair not already in out_path. Returns the NEW rows."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out) if resume else set()
    if not resume and out.exists():
        out.unlink()
    new_file = not out.exists()
    new_rows: list[dict] = []
    conditions = list(conditions)
    with open(out, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for sid in scenario_ids:
            for cond in conditions:
                if (sid, cond) in done:
                    continue
                try:
                    row = metrics_row(sid, cond, run_fn(sid, cond), tools)
                except NotImplementedError:
                    raise  # a condition that does not exist yet is a setup error, not a data point
                except Exception as exc:  # noqa: BLE001
                    row = failure_row(sid, cond, exc)
                writer.writerow(row)
                fh.flush()
                new_rows.append(row)
                progress(f"{sid:<16} {cond:<17} valid={row['valid']!s:<5} ratio={row['length_ratio_vs_optimal']} "
                         f"llm={row['llm_calls']}" + (f"  ERROR {row['error'][:60]}" if row["error"] else ""))
    return new_rows


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20, help="number of scenarios")
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=20)
    ap.add_argument("--cols", type=int, default=20)
    ap.add_argument("--density", type=float, default=0.05)
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    ap.add_argument("--tools", choices=["mcp", "inprocess", "stub"], default=None, help="overrides TOOL_BACKEND")
    ap.add_argument("--out", default="evaluation/results/eval.csv")
    ap.add_argument("--no-resume", action="store_true", help="start the CSV over")
    ap.add_argument("--max-steps", type=int, default=6)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from agents.config import load_config
    from agents.runner import build_llm, run_debate
    from agents.tool_client import make_tool_client

    config = load_config()
    if args.tools:
        config = config.with_overrides(tool_backend=args.tools)
    llm = build_llm(config)
    ids = make_scenario_ids(args.start_seed, args.n, args.rows, args.cols, args.density)
    with make_tool_client(config.tool_backend) as tools:
        run_fn = lambda sid, cond: run_debate(sid, cond, config=config, llm=llm, tools=tools, max_steps=args.max_steps)  # noqa: E731
        try:
            rows = run_eval(run_fn=run_fn, tools=tools, scenario_ids=ids, conditions=args.conditions,
                            out_path=args.out, resume=not args.no_resume)
        except NotImplementedError as exc:
            sys.exit(f"Cannot run: {exc}")
    print(f"\n{len(rows)} new runs -> {args.out}\nLLM stats: {llm.stats}\nNext: python -m evaluation.aggregate {args.out}")


if __name__ == "__main__":
    main()
