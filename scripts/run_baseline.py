"""Run one baseline or debate condition on a scenario and print what happened.

    python scripts/run_baseline.py --seed 21 --tools mcp
    python scripts/run_baseline.py --seed 21 --tools inprocess
    python scripts/run_baseline.py --seed 21 --tools inprocess --condition robodebate
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.config import load_config  # noqa: E402
from agents.runner import build_llm, run_debate  # noqa: E402
from agents.tool_client import make_tool_client  # noqa: E402
from shared.schemas import RunCondition  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=21)
ap.add_argument("--rows", type=int, default=20)
ap.add_argument("--cols", type=int, default=20)
ap.add_argument("--density", type=float, default=0.05)
ap.add_argument("--tools", choices=["mcp", "inprocess", "stub"], default=None, help="overrides TOOL_BACKEND")
ap.add_argument("--condition", choices=[condition.value for condition in RunCondition], default="single_agent")
ap.add_argument("--max-steps", type=int, default=6)
args = ap.parse_args()

config = load_config()
if args.tools:
    config = config.with_overrides(tool_backend=args.tools)
scenario_id = f"s{args.seed}-{args.rows}x{args.cols}-d{round(args.density * 100)}"

llm = build_llm(config)
with make_tool_client(config.tool_backend) as tools:
    result = run_debate(scenario_id, args.condition, config=config, llm=llm, tools=tools, max_steps=args.max_steps)
    verify = tools.call("get_result", {"result_id": result.final_verify_ref}) if result.final_verify_ref else {}

print(f"run_id      : {result.run_id}")
print(f"scenario    : {scenario_id}")
print(f"llm calls   : {result.llm_calls}   tool calls: {result.tool_calls}   ({llm.stats})")
print(f"error       : {result.error}")
keys = ["valid", "length", "length_ratio_vs_optimal", "min_clearance", "cells_below_margin", "first_low_clearance_cell"]
print("final path  :", {k: verify.get(k) for k in keys})
print(f"log         : {result.log_path}")
