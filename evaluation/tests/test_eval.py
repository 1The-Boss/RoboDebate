import csv
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from agents.scenario_utils import ensure_scenario
from agents.tool_client import InProcessToolClient
from evaluation import aggregate as agg
from evaluation.run_eval import FIELDS, failure_row, load_done, make_scenario_ids, run_eval, seed_of

CONDS = ["single_agent", "robodebate"]


def _fake_runner(tools, calls=None):
    """a = shortest path, c = clearance-penalised path; counts invocations."""
    def run(sid, cond):
        if calls is not None:
            calls.append((sid, cond))
        ensure_scenario(tools, sid)
        planner = tools.call("plan_astar", {"scenario_id": sid}) if cond == "single_agent" else tools.call("plan_dijkstra", {"scenario_id": sid, "lam": 16})
        v = tools.call("verify_path", {"scenario_id": sid, "path": planner["path"]})
        return SimpleNamespace(final_verify_ref=v["result_id"], llm_calls=2 if cond == "single_agent" else 9, tool_calls=3, error=None, run_id=f"{cond}-{sid}")
    return run


def _rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_scenario_ids_and_seed_of():
    assert make_scenario_ids(5, 3) == ["s5-20x20-d5", "s6-20x20-d5", "s7-20x20-d5"]
    assert seed_of("s21-20x20-d5") == 21


def test_run_eval_writes_rows_with_real_metrics_and_interleaves():
    t = InProcessToolClient()
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "e.csv")
        calls = []
        new = run_eval(run_fn=_fake_runner(t, calls), tools=t, scenario_ids=make_scenario_ids(21, 2), conditions=CONDS, out_path=out, progress=lambda s: None)
        assert len(new) == 4 and calls == [("s21-20x20-d5", "single_agent"), ("s21-20x20-d5", "robodebate"), ("s22-20x20-d5", "single_agent"), ("s22-20x20-d5", "robodebate")]
        rows = _rows(out)
        assert list(rows[0].keys()) == FIELDS
        a, c = rows[0], rows[1]
        assert a["valid"] == "True" and float(a["length_ratio_vs_optimal"]) == 1.0 and a["llm_calls"] == "2"
        assert int(c["cells_below_margin"]) < int(a["cells_below_margin"])  # the safe path really is safer
        assert float(c["length_ratio_vs_optimal"]) >= 1.0 and c["llm_calls"] == "9"


def test_resume_skips_finished_pairs_and_keeps_one_header():
    t = InProcessToolClient()
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "e.csv")
        run_eval(run_fn=_fake_runner(t), tools=t, scenario_ids=make_scenario_ids(21, 1), conditions=CONDS, out_path=out, progress=lambda s: None)
        calls = []
        new = run_eval(run_fn=_fake_runner(t, calls), tools=t, scenario_ids=make_scenario_ids(21, 2), conditions=CONDS, out_path=out, progress=lambda s: None)
        assert len(new) == 2 and all(sid == "s22-20x20-d5" for sid, _ in calls)
        assert len(_rows(out)) == 4 and Path(out).read_text().count("scenario_id,seed") == 1
        assert len(load_done(out)) == 4


def test_no_resume_starts_over():
    t = InProcessToolClient()
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "e.csv")
        for _ in range(2):
            run_eval(run_fn=_fake_runner(t), tools=t, scenario_ids=make_scenario_ids(21, 1), conditions=CONDS, out_path=out, resume=False, progress=lambda s: None)
        assert len(_rows(out)) == 2


def test_crash_becomes_an_invalid_row_but_not_implemented_aborts():
    t = InProcessToolClient()
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "e.csv")

        def boom(sid, cond):
            raise RuntimeError("model fell over")

        run_eval(run_fn=boom, tools=t, scenario_ids=["s1-20x20-d5"], conditions=["single_agent"], out_path=out, progress=lambda s: None)
        r = _rows(out)[0]
        assert r["valid"] == "False" and "RuntimeError: model fell over" in r["error"]

        def todo(sid, cond):
            raise NotImplementedError("Day 2")

        try:
            run_eval(run_fn=todo, tools=t, scenario_ids=["s2-20x20-d5"], conditions=["robodebate"], out_path=out, progress=lambda s: None)
        except NotImplementedError:
            assert len(_rows(out)) == 1  # nothing written for the aborted run
        else:
            raise AssertionError("expected NotImplementedError")


def test_missing_verify_ref_counts_as_invalid():
    t = InProcessToolClient()
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "e.csv")
        run_eval(run_fn=lambda s, c: SimpleNamespace(final_verify_ref=None, llm_calls=1, tool_calls=0, error="x", run_id="r"),
                 tools=t, scenario_ids=["s1-20x20-d5"], conditions=["single_agent"], out_path=out, progress=lambda s: None)
        assert _rows(out)[0]["valid"] == "False"


def test_failure_row_shape():
    assert set(failure_row("s3-20x20-d5", "robodebate", ValueError("x"))) == set(FIELDS)


# ------------------------------ aggregation (hand-computed numbers) -------------------------
def _csv(d, data):
    p = os.path.join(d, "x.csv")
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in data:
            base = {k: "" for k in FIELDS}
            base.update(r)
            w.writerow(base)
    return p


def _r(sid, cond, valid, ratio, clr, below, llm, coll=0, err=""):
    return dict(scenario_id=sid, seed=0, condition=cond, valid=valid, collisions=coll, length_ratio_vs_optimal=ratio,
                min_clearance=clr, weighted_cost=10, llm_calls=llm, tool_calls=2, cells_below_margin=below, length=40, error=err)


DATA = [
    _r("s1", "single_agent", True, 1.0, 1.0, 20, 2), _r("s1", "robodebate", True, 1.05, 2.0, 4, 10),
    _r("s2", "single_agent", False, "", 0.0, "", 2, coll=2, err="bad ref"), _r("s2", "robodebate", True, 1.10, 1.0, 6, 12),
    _r("s3", "single_agent", True, 1.0, 1.0, 10, 4), _r("s3", "robodebate", True, 1.0, 1.0, 8, 8),
]


def test_summarize_hand_computed():
    with tempfile.TemporaryDirectory() as d:
        s = agg.summarize(agg.read_rows([_csv(d, DATA)]))
    a, c = s["single_agent"], s["robodebate"]
    assert a["n"] == 3 and abs(a["validity_rate"] - 2 / 3) < 1e-9 and abs(a["collision_rate"] - 1 / 3) < 1e-9
    assert a["cost_ratio_mean"] == 1.0 and abs(a["llm_calls_mean"] - 8 / 3) < 1e-9 and abs(a["error_rate"] - 1 / 3) < 1e-9
    assert abs(a["unsafe_cells_mean"] - 15) < 1e-9  # invalid run excluded
    assert c["validity_rate"] == 1.0 and abs(c["cost_ratio_mean"] - (1.05 + 1.10 + 1.0) / 3) < 1e-9
    assert abs(c["min_clearance_mean"] - 4 / 3) < 1e-9 and list(s) == ["single_agent", "robodebate"]


def test_paired_hand_computed():
    with tempfile.TemporaryDirectory() as d:
        p = agg.paired(agg.read_rows([_csv(d, DATA)]), "single_agent", "robodebate")
    assert p["n"] == 3 and p["n_both_valid"] == 2 and p["only_b_valid"] == 1 and p["only_a_valid"] == 0
    assert abs(p["d_cost_ratio"] - 0.025) < 1e-9 and abs(p["d_min_clearance"] - 0.5) < 1e-9 and abs(p["d_unsafe_cells"] - (-9)) < 1e-9
    assert agg.paired([], "single_agent", "robodebate") is None


def test_markdown_chart_and_readme_injection():
    with tempfile.TemporaryDirectory() as d:
        rows = agg.read_rows([_csv(d, DATA)])
        summary = agg.summarize(rows)
        md = agg.to_markdown(summary, [agg.paired(rows, "single_agent", "robodebate")])
        assert "(a) Single agent" in md and "(c) RoboDebate" in md and "67%" in md and "Paired comparison" in md
        png = Path(d) / "c.png"
        assert agg.make_chart(summary, png) and png.stat().st_size > 1000
        readme = Path(d) / "README.md"
        readme.write_text("intro\n## Results\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\nouttro\n")
        agg.inject_readme(readme, "NEW TABLE")
        text = readme.read_text()
        assert "NEW TABLE" in text and "old" not in text and text.startswith("intro") and text.endswith("outtro\n")
        agg.inject_readme(readme, "AGAIN")  # idempotent
        assert readme.read_text().count("RESULTS:START") == 1


def test_main_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        agg.main([_csv(d, DATA), "--out", os.path.join(d, "out")])
        assert (Path(d) / "out" / "summary.md").exists() and (Path(d) / "out" / "summary.csv").exists()


def test_harness_runs_all_three_conditions_end_to_end_with_the_fake_llm():
    from types import SimpleNamespace as NS

    from agents.baseline import run_single_agent
    from agents.debate import run_debate_condition
    from agents.tests.helpers import DebateFakeLLM, ScriptedLLM, call, finish, good_final

    t = InProcessToolClient()

    def run(sid, cond):
        if cond == "single_agent":
            llm = ScriptedLLM([call("plan_astar"), finish(good_final("res_astar_%04d" % (t.store._counter + 1)))])
            o = run_single_agent(sid, llm, t)
        else:
            o = run_debate_condition(sid, cond, DebateFakeLLM(), t, engine="walk")
        return NS(final_verify_ref=o.final_verify_ref, llm_calls=o.llm_calls, tool_calls=o.tool_calls, error=o.error, run_id=f"{cond}-{sid}")

    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "e.csv")
        rows = run_eval(run_fn=run, tools=t, scenario_ids=make_scenario_ids(21, 2), conditions=["single_agent", "debate_no_verify", "robodebate"],
                        out_path=out, progress=lambda s: None)
        assert len(rows) == 6 and all(r["valid"] and not r["error"] for r in rows)
        summary = agg.summarize(agg.read_rows([out]))
        assert list(summary) == ["single_agent", "debate_no_verify", "robodebate"]
        assert summary["robodebate"]["unsafe_cells_mean"] < summary["single_agent"]["unsafe_cells_mean"]  # the verified debate picks the safer path
        assert summary["robodebate"]["llm_calls_mean"] > summary["single_agent"]["llm_calls_mean"]
        assert agg.paired(agg.read_rows([out]), "single_agent", "robodebate")["n"] == 2
