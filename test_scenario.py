from collections import deque

import numpy as np

from backend.scenario import (
    generate_scenario, grid_array, is_solvable, make_scenario_id, parse_scenario_id,
)
from shared.constants import ENDPOINT_CLEAR_RADIUS, GRID_FREE


def test_same_seed_same_grid():
    assert generate_scenario(7) == generate_scenario(7)


def test_different_seeds_differ():
    assert generate_scenario(1)["grid"] != generate_scenario(2)["grid"]


def test_shape_values_and_endpoints():
    sc = generate_scenario(3, rows=12, cols=15, density=0.1)
    g = grid_array(sc)
    assert g.shape == (12, 15)
    assert set(np.unique(g)) <= {0, 1}
    assert sc["start"] == [0, 0] and sc["goal"] == [11, 14]
    assert g[0, 0] == GRID_FREE and g[11, 14] == GRID_FREE


def test_endpoint_zones_are_clear():
    k = ENDPOINT_CLEAR_RADIUS
    g = grid_array(generate_scenario(11))
    assert (g[: k + 1, : k + 1] == GRID_FREE).all()
    assert (g[-(k + 1):, -(k + 1):] == GRID_FREE).all()


def test_always_solvable_across_seeds_and_densities():
    for seed in range(40):
        for density in (0.0, 0.05, 0.3, 0.5):
            sc = generate_scenario(seed, 20, 20, density)
            assert is_solvable(grid_array(sc), (0, 0), (19, 19)), (seed, density)


def test_small_grids_work():
    for rows, cols in ((3, 3), (5, 7), (8, 10)):
        sc = generate_scenario(1, rows, cols, 0.2)
        assert is_solvable(grid_array(sc), (0, 0), (rows - 1, cols - 1))


def test_gated_walls_leave_gaps():
    g = grid_array(generate_scenario(4, 20, 20, 0.0))
    walls = [c for c in range(20) if (g[:, c] == 1).sum() >= 10]
    assert walls, "expected at least one gated wall"
    for c in walls:
        assert (g[:, c] == 0).sum() >= 1  # every wall has a gap


def test_scenario_id_roundtrip():
    sid = make_scenario_id(17, 20, 20, 0.05)
    assert sid == "s17-20x20-d5"
    assert parse_scenario_id(sid) == (17, 20, 20, 0.05)


def test_bad_arguments():
    for bad in (dict(rows=2), dict(cols=2), dict(density=1.0), dict(density=-0.1)):
        try:
            generate_scenario(1, **bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
    try:
        parse_scenario_id("nonsense")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
