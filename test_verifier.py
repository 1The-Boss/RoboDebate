import numpy as np

from backend.planners import astar
from backend.scenario import generate_scenario, grid_array
from backend.verifier import normalize_path, verify_path


def _empty_scenario(rows=3, cols=3, obstacles=()):
    grid = [[0] * cols for _ in range(rows)]
    for r, c in obstacles:
        grid[r][c] = 1
    return {"scenario_id": "t", "seed": 0, "rows": rows, "cols": cols, "density": 0.0,
            "grid": grid, "start": [0, 0], "goal": [rows - 1, cols - 1]}


GOOD = [[0, 0], [0, 1], [0, 2], [1, 2], [2, 2]]


def test_valid_path_hand_computed_metrics():
    v = verify_path(_empty_scenario(), GOOD)
    assert v["valid"] and v["collisions"] == [] and v["violations"] == []
    assert v["first_violation_cell"] is None
    assert v["length"] == 4 and v["optimal_length"] == 4 and v["length_ratio_vs_optimal"] == 1.0
    assert v["min_clearance"] == 3.0 and v["meets_margin"] is True and v["cells_below_margin"] == 0
    assert v["first_low_clearance_cell"] is None
    assert abs(v["weighted_cost"] - 4 * (1 + 4.0 / 3.5)) < 1e-3


def test_obstacle_collision_reported_with_first_cell():
    sc = _empty_scenario(obstacles=[(1, 1)])
    v = verify_path(sc, [[0, 0], [0, 1], [1, 1], [1, 2], [2, 2]])
    assert not v["valid"]
    assert v["collisions"] == [[1, 1]]
    assert v["first_violation_cell"] == [1, 1]
    assert v["violations"][0] == {"type": "obstacle", "cell": [1, 1], "step_index": 2}
    assert v["length_ratio_vs_optimal"] is None
    assert v["min_clearance"] == 0.0


def test_non_adjacent_step_and_bad_endpoints():
    sc = _empty_scenario()
    v = verify_path(sc, [[0, 0], [1, 1], [2, 2]])  # diagonal jump
    assert not v["valid"] and v["violations"][0]["type"] == "non_adjacent_step"
    v = verify_path(sc, [[0, 1], [0, 2], [1, 2], [2, 2]])  # does not start at start
    assert not v["valid"] and v["violations"][0]["type"] == "bad_endpoint" and v["first_violation_cell"] == [0, 1]
    v = verify_path(sc, [[0, 0], [0, 1]])  # does not reach goal
    assert not v["valid"] and v["violations"][-1] == {"type": "bad_endpoint", "cell": [0, 1], "step_index": 1}


def test_repeated_cell_is_a_violation():
    v = verify_path(_empty_scenario(), [[0, 0], [0, 0], [0, 1], [0, 2], [1, 2], [2, 2]])
    assert not v["valid"] and v["violations"][0]["type"] == "non_adjacent_step"


def test_out_of_bounds():
    v = verify_path(_empty_scenario(), [[0, 0], [0, 1], [0, 2], [0, 3], [1, 3], [2, 3], [2, 2]])
    assert not v["valid"]
    assert any(x["type"] == "out_of_bounds" for x in v["violations"])
    assert [0, 3] in v["collisions"]


def test_empty_path():
    v = verify_path(_empty_scenario(), [])
    assert not v["valid"] and v["length"] == 0 and v["first_violation_cell"] == [0, 0]


def test_malformed_paths_raise():
    for bad in ("abc", [[0]], [[0, 1, 2]], [["a", "b"]], [[0.5, 1]], [[True, 0]], None):
        try:
            normalize_path(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


def test_low_clearance_cell_found():
    # obstacle at (1, 1); path along the top row passes next to it
    sc = _empty_scenario(obstacles=[(1, 1)])
    v = verify_path(sc, [[0, 0], [0, 1], [0, 2], [1, 2], [2, 2]])
    assert v["valid"]
    assert v["min_clearance"] == 1.0
    assert v["first_low_clearance_cell"] == [0, 1]
    assert v["cells_below_margin"] == 3 and v["meets_margin"] is False  # (0,1), (0,2), (1,2)


def test_endpoints_excluded_from_clearance_metrics():
    # start (0,0) is diagonal-adjacent to the obstacle, but start/goal are not counted
    sc = _empty_scenario(obstacles=[(1, 1)])
    v = verify_path(sc, GOOD)
    assert v["first_low_clearance_cell"] != [0, 0] and v["first_low_clearance_cell"] != [2, 2]


def test_real_astar_paths_verify_as_valid_and_optimal():
    for seed in range(10):
        sc = generate_scenario(seed)
        res = astar(grid_array(sc), (0, 0), (19, 19))
        v = verify_path(sc, res["path"])
        assert v["valid"] and v["length"] == res["length"] and v["length_ratio_vs_optimal"] == 1.0


def test_numpy_integers_accepted():
    cells = [(np.int64(r), np.int64(c)) for r, c in GOOD]
    assert verify_path(_empty_scenario(), cells)["valid"]
