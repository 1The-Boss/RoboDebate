"""Readable transcript from a JSON-lines run log (owned by B).

    python -m agents.transcript logs/<run_id>.jsonl            # prints markdown
    python -m agents.transcript logs/<run_id>.jsonl --out t.md
    python -m agents.transcript logs --out transcripts.md      # combines all logs

Generic on purpose: it understands the tool-loop messages, tool calls and results, gate decisions,
verdicts and errors, and falls back to compact JSON for any payload it does not recognise, so it
keeps working as the debate nodes add new message types.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Optional

from agents.logging_utils import read_log

KEY_METRICS = ("result_id", "found", "valid", "length", "length_ratio_vs_optimal", "cost", "min_clearance",
               "cells_below_margin", "first_low_clearance_cell", "first_violation_cell", "within_budget",
               "shorter", "safer", "nodes_expanded", "error")


def _j(x, limit: int = 300) -> str:
    s = json.dumps(x, default=str)
    return s if len(s) <= limit else s[:limit] + "…"


def _metrics(result: dict) -> str:
    return ", ".join(f"{k}={_j(result[k])}" for k in KEY_METRICS if k in result) or _j(result)


def _body(ev: dict) -> str:
    kind, p = ev["kind"], ev.get("payload", {})
    if kind == "message":
        if p.get("action") == "call_tool":
            return f"*{p.get('reasoning', '')}*\n\nCalls `{p.get('tool')}` with `{_j(p.get('args', {}))}`"
        if p.get("action") == "finish" and "claims" in p.get("final", {}):
            rows = [f"- {c.get('text')}  _(metric={c.get('metric')}, value={c.get('value')}, evidence={c.get('tool_result_ref')})_" for c in p["final"]["claims"]]
            return f"*{p.get('reasoning', '')}*\n\n**Critique**\n" + "\n".join(rows)
        if p.get("action") == "finish" and "responses" in p.get("final", {}):
            f = p["final"]
            rows = [f"- claim {r.get('claim_index')}: **{r.get('stance')}**. {r.get('text')}" for r in f["responses"]]
            return f"*{p.get('reasoning', '')}*\n\n**Rebuttal** (will revise: {f.get('will_revise')})\n" + "\n".join(rows)
        if p.get("action") == "finish":
            f = p.get("final", {})
            return (f"*{p.get('reasoning', '')}*\n\n**Final answer**: path from `{f.get('planner_result_ref')}`, params `{_j(f.get('params', {}))}`\n\n"
                    f"> {f.get('justification', '')}")
        if p.get("stage") == "proposal":
            return (f"**Proposal** by {p.get('agent')} (round {p.get('round')}): path from `{p.get('planner_result_ref')}`, params `{_j(p.get('params', {}))}`\n\n"
                    f"> {p.get('justification', '')}")
        if "text" in p:
            return str(p["text"])
        if "note" in p:
            return str(p["note"]) + (f" ({_j({k: v for k, v in p.items() if k != 'note'})})" if len(p) > 1 else "")
        return _j(p)
    if kind == "tool_call":
        return f"→ `{p.get('tool')}` `{_j(p.get('args', {}))}`" + ("  **(rejected: tool not allowed)**" if p.get("rejected") else "")
    if kind == "tool_result":
        return f"← `{p.get('tool')}`: {_metrics(p.get('result', {}))}"
    if kind == "gate":
        if "claims" in p:
            rows = [f"- claim {c['index']}: **{c['status']}**. {c['reason']}" for c in p["claims"]]
            return f"Evidence gate ({p.get('mode')}): {p.get('author')} on {p.get('target')} is **{p.get('evidence_status')}**\n" + "\n".join(rows)
        if "agents" in p:
            rows = [f"- {a}: {'ok' if d['ok'] else 'FAILED'}. {d['reason']}" for a, d in p["agents"].items()]
            return f"Verification (ok={p.get('verification_ok')})\n" + "\n".join(rows)
        return "Gate: " + _j(p)
    if kind == "verdict":
        return "\n".join(f"- **{k}**: {_j(v, 600)}" for k, v in p.items())
    if kind == "error":
        return "⚠ " + _j(p)
    return _j(p)


def render_transcript(events: Iterable[dict]) -> str:
    events = list(events)
    if not events:
        return "# Transcript\n\n(empty log)\n"
    counts: dict[str, int] = {}
    for e in events:
        counts[e["kind"]] = counts.get(e["kind"], 0) + 1
    lines = [f"# Transcript: {events[0]['run_id']}", "", "Events: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())), ""]
    node = None
    for e in events:
        if e["node"] != node:
            node = e["node"]
            lines += [f"## {node}", ""]
        lines += [f"**[{e['seq']}] {e['kind']}** ({e['ts']})", "", _body(e), ""]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="JSON-lines log file or directory of .jsonl logs")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    log_path = Path(args.log)
    if log_path.is_dir():
        log_paths = sorted(log_path.glob("*.jsonl"))
        if not log_paths:
            ap.error(f"no .jsonl logs found in {log_path}")
    elif log_path.is_file():
        log_paths = [log_path]
    else:
        ap.error(f"log file or directory does not exist: {log_path}")

    text = "\n\n---\n\n".join(render_transcript(read_log(path)) for path in log_paths)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
