from .schemas import *

# 1. good planner result parses
PlannerResult(result_id="res_astar_0001", tool="plan_astar", scenario_id="s1",
              params={"heuristic_weight": 1.0}, found=True, path=[[0, 0], [0, 1]],
              length=1, cost=1.0, nodes_expanded=3)

# 2. bad result id is rejected
try:
    PlannerResult(result_id="bad", tool="plan_astar", scenario_id="s1", params={},
                  found=True, path=[[0, 0]], length=0, cost=0, nodes_expanded=1)
    print("FAIL: bad id accepted")
except Exception:
    print("ok: bad id rejected")

# 3. scenario with start on an obstacle is rejected
try:
    Scenario(scenario_id="s1", seed=1, rows=3, cols=3, density=0.1,
             grid=[[1, 0, 0], [0, 0, 0], [0, 0, 0]], start=(0, 0), goal=(2, 2))
    print("FAIL: obstacle start accepted")
except Exception:
    print("ok: obstacle start rejected")

# 4. judge must cite a result when it names a winner
try:
    JudgeVerdict(winner="safety", scores={}, rationale="x" * 25)
    print("FAIL: winner without evidence accepted")
except Exception:
    print("ok: winner without evidence rejected")