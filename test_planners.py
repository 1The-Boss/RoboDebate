from collections import deque

import numpy as np

from backend.planners import astar, clearance_map, dijkstra_penalised, shortest_length
from backend.scenario import MOVES, generate_scenario, grid_array
from shared.constants import CLEARANCE_EPS


def _bfs_length(grid, start, goal):
    """Independent shortest-path oracle."""
    rows, cols = grid.shape
    dist = {start: 0}
    q = deque([start])
    while q:
        cell = q.popleft()
        if cell == goal:
            return dist[cell]
        for dr, dc in MOVES:
            nb = (cell[0] + dr, cell[1] + dc)
            if 0 <= nb[0] < rows and 0 <= nb[1] < cols and grid[nb] == 0 and nb not in dist:
                dist[nb] = dist[cell] + 1
                q.append(nb)
    return None


def _penalised_cost(path, clear, lam):
    return sum(1.0 + lam / (clear[tuple(c)] + CLEARANCE_EPS) for c in path[1:])


def _is_valid_path(grid, path, start, goal):
    if tuple(path[0]) != start or tuple(path[-1]) != goal:
        return False
    for (r, c), (r2, c2) in zip(path, path[1:]):
        if abs(r - r2) + abs(c - c2) != 1 or grid[r2, c2] != 0:
            return False
    return grid[path[0]] == 0


def test_clearance_known_values():
    g = np.zeros((3, 3), dtype=int)
    g[1, 1] = 1
    cl = clearance_map(g)
    assert cl[1, 1] == 0
    assert abs(cl[0, 1] - 1.0) < 1e-9 and abs(cl[1, 0] - 1.0) < 1e-9
    assert abs(cl[0, 0] - 2 ** 0.5) < 1e-9


def test_clearance_without_obstacles_is_max_dim():
    cl = clearance_map(np.zeros((4, 6), dtype=int))
    assert (cl == 6.0).all()


def test_astar_matches_bfs_on_many_seeds():
    for seed in range(30):
        sc = generate_scenario(seed, 20, 20, 0.15)
        g = grid_array(sc)
        res = astar(g, (0, 0), (19, 19))
        assert res["found"]
        assert res["length"] == _bfs_length(g, (0, 0), (19, 19)), seed
        assert res["cost"] == res["length"] == len(res["path"]) - 1
        assert _is_valid_path(g, res["path"], (0, 0), (19, 19))


def test_weighted_astar_is_valid_and_never_shorter_than_optimal():
    for seed in range(15):
        g = grid_array(generate_scenario(seed))
        opt = shortest_length(g, (0, 0), (19, 19))
        greedy = astar(g, (0, 0), (19, 19), heuristic_weight=5.0)
        assert greedy["found"] and _is_valid_path(g, greedy["path"], (0, 0), (19, 19))
        assert greedy["length"] >= opt


def test_weighted_astar_expands_no_more_nodes_on_average():
    plain = greedy = 0
    for seed in range(20):
        g = grid_array(generate_scenario(seed))
        plain += astar(g, (0, 0), (19, 19), 1.0)["nodes_expanded"]
        greedy += astar(g, (0, 0), (19, 19), 5.0)["nodes_expanded"]
    assert greedy <= plain


def test_astar_rejects_weight_below_one():
    try:
        astar(np.zeros((3, 3), dtype=int), (0, 0), (2, 2), 0.5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_unreachable_goal():
    g = np.zeros((5, 5), dtype=int)
    g[:, 2] = 1  # full wall
    for res in (astar(g, (0, 0), (4, 4)), dijkstra_penalised(g, (0, 0), (4, 4), 2.0, length_budget=10)):
        assert res["found"] is False and res["path"] == [] and res["length"] == 0
    assert dijkstra_penalised(g, (0, 0), (4, 4), 2.0, length_budget=10)["within_budget"] is False
    assert shortest_length(g, (0, 0), (4, 4)) is None


def test_dijkstra_lam_zero_equals_shortest():
    for seed in range(15):
        g = grid_array(generate_scenario(seed))
        res = dijkstra_penalised(g, (0, 0), (19, 19), 0.0)
        assert res["length"] == shortest_length(g, (0, 0), (19, 19))
        assert abs(res["cost"] - res["length"]) < 1e-9


def test_dijkstra_is_optimal_under_its_own_cost():
    """No other valid path (here: the A* path) can be cheaper under the penalised cost."""
    for seed in range(20):
        g = grid_array(generate_scenario(seed))
        cl = clearance_map(g)
        for lam in (1.0, 8.0, 32.0):
            d = dijkstra_penalised(g, (0, 0), (19, 19), lam, clearance=cl)
            a = astar(g, (0, 0), (19, 19))
            assert _is_valid_path(g, d["path"], (0, 0), (19, 19))
            assert abs(d["cost"] - _penalised_cost(d["path"], cl, lam)) < 1e-6
            assert d["cost"] <= _penalised_cost(a["path"], cl, lam) + 1e-9


def test_dijkstra_avoids_obstacles_more_than_astar_on_average():
    unsafe_a = unsafe_d = 0
    for seed in range(30):
        g = grid_array(generate_scenario(seed))
        cl = clearance_map(g)
        a = astar(g, (0, 0), (19, 19))
        d = dijkstra_penalised(g, (0, 0), (19, 19), 16.0, clearance=cl)
        unsafe_a += sum(cl[tuple(c)] < 2.0 for c in a["path"][1:-1])
        unsafe_d += sum(cl[tuple(c)] < 2.0 for c in d["path"][1:-1])
    assert unsafe_d < 0.6 * unsafe_a


def test_dijkstra_within_budget_flag():
    g = grid_array(generate_scenario(21))
    base = dijkstra_penalised(g, (0, 0), (19, 19), 16.0)
    assert dijkstra_penalised(g, (0, 0), (19, 19), 16.0, length_budget=base["length"])["within_budget"] is True
    assert dijkstra_penalised(g, (0, 0), (19, 19), 16.0, length_budget=base["length"] - 1)["within_budget"] is False
    assert base["within_budget"] is None


def test_dijkstra_rejects_negative_lam():
    try:
        dijkstra_penalised(np.zeros((3, 3), dtype=int), (0, 0), (2, 2), -1.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
