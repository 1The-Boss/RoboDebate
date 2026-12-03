"""Tests for Floyd-Warshall, PRM, RRT and the learned selector (plain asserts, no fixtures)."""
import math

import numpy as np

from backend import learned
from backend.planners import astar, clearance_map, dijkstra_penalised, shortest_length
from backend.planners_extra import floyd_warshall, prm, raster_free, rrt
from backend.scenario import generate_scenario
from backend.verifier import verify_path

SEEDS = (21, 22, 23, 306986843)


def _setup(seed):
    sc = generate_scenario(seed)
    g = np.array(sc["grid"])
    return sc, g, tuple(sc["start"]), tuple(sc["goal"]), clearance_map(g)


def test_floyd_warshall_matches_dijkstra_cost_for_every_lam():
    for seed in SEEDS:
        sc, g, s, t, cl = _setup(seed)
        for lam in (0.0, 1.0, 4.0, 16.0):
            d, f = dijkstra_penalised(g, s, t, lam, None, cl), floyd_warshall(g, s, t, lam, cl)
            assert f["found"] and abs(d["cost"] - f["cost"]) < 1e-6
            assert verify_path(sc, f["path"])["valid"]


def test_floyd_warshall_lam_zero_is_shortest():
    for seed in SEEDS:
        sc, g, s, t, cl = _setup(seed)
        assert floyd_warshall(g, s, t, 0.0, cl)["length"] == shortest_length(g, s, t)


def test_sampling_planners_return_valid_paths_and_are_reproducible():
    for seed in SEEDS:
        sc, g, s, t, cl = _setup(seed)
        for fn in (lambda: prm(g, s, t, seed=seed), lambda: rrt(g, s, t, seed=seed)):
            a, b = fn(), fn()
            assert a["found"] and a["path"] == b["path"]
            assert verify_path(sc, a["path"])["valid"]
            assert a["length"] >= shortest_length(g, s, t)  # never shorter than optimal


def test_sampling_planners_vary_with_seed():
    sc, g, s, t, cl = _setup(21)
    assert len({tuple(map(tuple, rrt(g, s, t, seed=k)["path"])) for k in range(6)}) > 1
    assert len({tuple(map(tuple, prm(g, s, t, seed=k)["path"])) for k in range(6)}) > 1


def test_raster_free_blocks_on_obstacles_and_is_4_connected():
    g = np.zeros((6, 6), dtype=int)
    g[2, 2] = 1
    assert raster_free(g, (0, 0), (5, 5)) is None or all(
        abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(*(lambda p: (p, p[1:]))(raster_free(g, (0, 0), (5, 5)))))
    p = raster_free(g, (0, 0), (0, 5))
    assert p == [(0, c) for c in range(6)]
    assert raster_free(g, (2, 0), (2, 5)) is None


def test_utility_is_zero_for_invalid_and_orders_paths_sensibly():
    assert learned.utility({"valid": False}, 44) == 0.0
    good = {"valid": True, "length": 38, "length_ratio_vs_optimal": 1.0, "min_clearance": 2.0, "cells_below_margin": 0}
    worse = dict(good, cells_below_margin=10, length=44, length_ratio_vs_optimal=44 / 38)
    over = dict(good, length=50, length_ratio_vs_optimal=50 / 38)
    assert learned.utility(good, 44) > learned.utility(worse, 44) > 0
    assert learned.utility(over, 44) < learned.utility(good, 44)


def test_selector_trains_saves_loads_and_predicts_consistently(tmp_path=None):
    import tempfile
    from pathlib import Path

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, len(learned.FEATURE_NAMES)))
    Y = np.clip(5 + X[:, :len(learned.ARMS)] * 2, 0, 10)
    m = learned.fit_selector(X, Y, members=2, epochs=200)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "m.npz"
        m.save(path)
        m2 = learned.Selector.load(path)
    assert np.allclose(m.predict(X), m2.predict(X))
    assert m.predict(X).shape == (120, len(learned.ARMS))


def test_shipped_model_recommends_a_runnable_arm():
    from backend.store import ResultStore
    from backend import tools

    store = ResultStore()
    sc = tools.get_scenario(31337, store=store)
    rec = tools.recommend_planner(sc["scenario_id"], store=store)
    assert rec["in_distribution"] is True and rec["arm"] in learned.ARM_NAMES
    fn = getattr(tools, rec["recommended_tool"])
    out = fn(sc["scenario_id"], store=store, **rec["recommended_params"])
    assert out["found"] and tools.verify_path(sc["scenario_id"], out["path"], store=store)["valid"]


def test_recommend_declines_outside_training_distribution():
    from backend.store import ResultStore
    from backend import tools

    store = ResultStore()
    sc = tools.get_scenario(7, density=0.15, store=store)
    rec = tools.recommend_planner(sc["scenario_id"], store=store)
    assert rec["in_distribution"] is False and rec["arm"] == "dijkstra_budget"
