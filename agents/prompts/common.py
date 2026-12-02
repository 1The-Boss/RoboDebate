"""Prompt pieces shared by every agent (owned by B)."""

TOOLS_AND_PROTOCOL = """\
You plan robot paths on a grid. Movement is 4-connected (up, down, left, right). Cells are [row, col]; row 0 is the top line of the map and col 0 is the left column.

TOOLS (the scenario_id is filled in for you; never pass it):
- plan_astar(heuristic_weight=1.0): A* shortest-path search. heuristic_weight >= 1.0; 1.0 gives the shortest path and breaks equal-length ties toward higher clearance, larger is greedier and may be longer. Returns result_id, length (moves), cost, nodes_expanded.
- plan_dijkstra(lam, length_budget=null): Dijkstra on a clearance-penalised cost map. Entering a cell costs 1 + lam/(clearance+0.5). With lam > 0 and a length_budget, it chooses the path with the fewest cells below the safety margin among paths that fit, breaking ties by penalised cost. If no path fits, it falls back to ordinary Dijkstra and reports within_budget=false. With no budget or lam=0, it runs ordinary Dijkstra.
- verify_path(path_ref): check a path produced by a planner. Pass path_ref = a result_id from plan_astar / plan_dijkstra. Returns valid, collisions, length, optimal_length, length_ratio_vs_optimal, min_clearance, mean_clearance, cells_below_margin, first_low_clearance_cell, first_violation_cell, weighted_cost.
- compare_paths(path_a_ref, path_b_ref): compare two planner results (a, b): which is shorter, which is safer, and the deltas (a minus b).
- get_result(result_id): fetch any earlier tool result.

Clearance is the straight-line distance (in cells) from a cell to the nearest obstacle; 1.0 means touching an obstacle, and anything below 2.0 counts as below the safety margin. Start and goal cells are not counted in clearance metrics.

You never type path coordinates. Paths always come from planner results, and you refer to them by result_id.

HOW TO REPLY. Every reply is ONE JSON object, in one of two forms.
To use a tool:
{"reasoning": "<one or two sentences>", "action": "call_tool", "tool": "<tool name>", "args": {<arguments>}}
To give your final answer:
{"reasoning": "<one or two sentences>", "action": "finish", "final": {<final answer, described below>}}
Use as few tool calls as you need. Tool results come back as the next message. You have a limited number of steps and must finish before they run out.
"""
