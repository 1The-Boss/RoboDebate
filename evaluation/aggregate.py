"""Turn evaluation CSVs into the results table, paired comparisons and charts (owned by A).

    python -m evaluation.aggregate evaluation/results/eval.csv --readme README.md

Writes summary.md, summary.csv and comparison.png next to the CSV (or into --out), and, with
--readme, replaces the block between <!-- RESULTS:START --> and <!-- RESULTS:END --> in the README.
Standard library only (matplotlib is needed just for the chart).
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path
from typing import Iterable, Optional

LABELS = {"single_agent": "(a) Single agent", "debate_no_verify": "(b) Debate, no verification", "robodebate": "(c) RoboDebate"}
ORDER = list(LABELS)
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _b(x: str) -> bool:
    return str(x).strip().lower() in ("true", "1", "yes")


def _f(x: str) -> Optional[float]:
    return None if x in ("", None, "None") else float(x)


def read_rows(paths: Iterable[str | Path]) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append({
                    "scenario_id": r["scenario_id"], "condition": r["condition"], "valid": _b(r["valid"]),
                    "collisions": int(float(r["collisions"] or 0)), "ratio": _f(r["length_ratio_vs_optimal"]),
                    "min_clearance": _f(r["min_clearance"]) or 0.0, "weighted_cost": _f(r["weighted_cost"]) or 0.0,
                    "llm_calls": int(float(r["llm_calls"] or 0)), "tool_calls": int(float(r["tool_calls"] or 0)),
                    "below_margin": _f(r.get("cells_below_margin", "")), "error": r.get("error", "") or "",
                })
    return rows


def _mean(xs: list[float]) -> Optional[float]:
    return st.fmean(xs) if xs else None


def summarize(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for cond in [c for c in ORDER if any(r["condition"] == c for r in rows)]:
        rs = [r for r in rows if r["condition"] == cond]
        ok = [r for r in rs if r["valid"]]
        ratios = [r["ratio"] for r in ok if r["ratio"] is not None]
        out[cond] = {
            "n": len(rs),
            "validity_rate": sum(r["valid"] for r in rs) / len(rs),
            "collision_rate": sum(r["collisions"] > 0 for r in rs) / len(rs),
            "cost_ratio_mean": _mean(ratios), "cost_ratio_median": st.median(ratios) if ratios else None,
            "min_clearance_mean": _mean([r["min_clearance"] for r in ok]),
            "unsafe_cells_mean": _mean([r["below_margin"] for r in ok if r["below_margin"] is not None]),
            "llm_calls_mean": _mean([r["llm_calls"] for r in rs]), "tool_calls_mean": _mean([r["tool_calls"] for r in rs]),
            "error_rate": sum(bool(r["error"]) for r in rs) / len(rs),
        }
    return out


def paired(rows: list[dict], a: str, b: str) -> Optional[dict]:
    """Compare condition b against a on scenarios where both have a row."""
    by = {c: {r["scenario_id"]: r for r in rows if r["condition"] == c} for c in (a, b)}
    common = sorted(set(by[a]) & set(by[b]))
    if not common:
        return None
    both_valid = [(by[a][s], by[b][s]) for s in common if by[a][s]["valid"] and by[b][s]["valid"]]
    d_ratio = [y["ratio"] - x["ratio"] for x, y in both_valid if x["ratio"] is not None and y["ratio"] is not None]
    d_clear = [y["min_clearance"] - x["min_clearance"] for x, y in both_valid]
    d_unsafe = [y["below_margin"] - x["below_margin"] for x, y in both_valid if x["below_margin"] is not None and y["below_margin"] is not None]
    return {
        "a": a, "b": b, "n": len(common), "n_both_valid": len(both_valid),
        "only_b_valid": sum(by[b][s]["valid"] and not by[a][s]["valid"] for s in common),
        "only_a_valid": sum(by[a][s]["valid"] and not by[b][s]["valid"] for s in common),
        "d_cost_ratio": _mean(d_ratio), "d_min_clearance": _mean(d_clear), "d_unsafe_cells": _mean(d_unsafe),
    }


def _fmt(x, nd=2, pct=False):
    if x is None:
        return "n/a"
    return f"{100 * x:.0f}%" if pct else f"{x:.{nd}f}"


def to_markdown(summary: dict, pairs: list[dict]) -> str:
    lines = ["| Condition | Runs | Valid | Collision | Cost / optimal (mean) | Min clearance (valid) | Unsafe cells (valid) | LLM calls / run |",
             "|---|---|---|---|---|---|---|---|"]
    for cond, s in summary.items():
        lines.append(f"| {LABELS[cond]} | {s['n']} | {_fmt(s['validity_rate'], pct=True)} | {_fmt(s['collision_rate'], pct=True)} | "
                     f"{_fmt(s['cost_ratio_mean'], 3)} | {_fmt(s['min_clearance_mean'])} | {_fmt(s['unsafe_cells_mean'], 1)} | {_fmt(s['llm_calls_mean'], 1)} |")
    lines += ["", "Cost / optimal is path length divided by the shortest possible (1.000 is optimal), over valid paths only. "
              "Unsafe cells are path cells with clearance below the safety margin."]
    if pairs:
        lines += ["", "**Paired comparison** (same scenarios; differences are second condition minus first, over scenarios where both paths are valid):", "",
                  "| Comparison | Scenarios | Both valid | Only 2nd valid | Only 1st valid | Δ cost ratio | Δ min clearance | Δ unsafe cells |",
                  "|---|---|---|---|---|---|---|---|"]
        for p in pairs:
            lines.append(f"| {LABELS[p['a']]} → {LABELS[p['b']]} | {p['n']} | {p['n_both_valid']} | {p['only_b_valid']} | {p['only_a_valid']} | "
                         f"{_fmt(p['d_cost_ratio'], 3)} | {_fmt(p['d_min_clearance'])} | {_fmt(p['d_unsafe_cells'], 1)} |")
    return "\n".join(lines)


def make_chart(summary: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    conds = list(summary)
    names = [LABELS[c].split(" ", 1)[0] + "\n" + LABELS[c].split(" ", 1)[1].replace(", ", ",\n", 1) for c in conds]
    panels = [("Validity rate", "validity_rate", True), ("Collision rate", "collision_rate", True),
              ("Cost / optimal (valid paths)", "cost_ratio_mean", False), ("LLM calls per run", "llm_calls_mean", False)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, (title, key, pct) in zip(axes, panels):
        vals = [(summary[c][key] or 0.0) * (100 if pct else 1) for c in conds]
        bars = ax.bar(range(len(conds)), vals, color=["#8da0cb", "#fc8d62", "#66c2a5"][: len(conds)])
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(conds)), names, fontsize=7)
        if key == "cost_ratio_mean":
            ax.set_ylim(min(1.0, min(vals) - 0.05) if vals else 0, None)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}%" if pct else f"{v:.2f}" if key == "cost_ratio_mean" else f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def inject_readme(readme: Path, block: str) -> None:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"{readme} has no {START} ... {END} markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default=None, help="output folder (default: next to the first CSV)")
    ap.add_argument("--readme", default=None)
    args = ap.parse_args(argv)

    rows = read_rows(args.csv)
    if not rows:
        raise SystemExit("no rows found")
    summary = summarize(rows)
    present = list(summary)
    pairs = [p for p in (paired(rows, a, b) for a, b in (("single_agent", "robodebate"), ("debate_no_verify", "robodebate")) if a in present and b in present) if p]
    md = to_markdown(summary, pairs)
    out = Path(args.out or Path(args.csv[0]).parent)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(md + "\n", encoding="utf-8")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["condition"] + list(next(iter(summary.values()))))
        for c, s in summary.items():
            w.writerow([c] + [s[k] for k in s])
    charted = make_chart(summary, out / "comparison.png")
    if args.readme:
        inject_readme(Path(args.readme), md + ("\n\n![comparison](evaluation/results/comparison.png)" if charted else ""))
    print(md)
    print(f"\nWrote {out}/summary.md, summary.csv" + (", comparison.png" if charted else " (matplotlib missing: no chart)"))


if __name__ == "__main__":
    main()
