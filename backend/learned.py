"""Learned planner selector (owned by A).

Instead of an agent nudging `lam` / `heuristic_weight` on the same two algorithms, a model trained on
many generated maps looks at the MAP and predicts how well each candidate planner would score, then
recommends the best one. Candidates ("arms") come from all five algorithm families.

Score ("utility", 0-10) mirrors the judge rubric on the criteria that Python can verify
(agents/rubric.json): path_efficiency 0.30, safety_margin 0.30, constraint_adherence 0.15, renormalised
to 0-10. evidence_quality (0.25) is about the agents' arguments, so it is not part of the label.

The model is a small multi-output MLP in plain numpy (no new dependency), an ensemble of a few seeds,
stored as a .npz file (no pickle). Train / evaluate with scripts/train_planner_model.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from backend.planners import astar, clearance_map, dijkstra_penalised
from backend.planners_extra import floyd_warshall, prm, rrt
from backend.verifier import verify_path
from shared.constants import SAFETY_MARGIN

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "planner_selector.npz"

# name, tool, fixed params (length_budget / seed are filled in per map)
ARMS = [
    ("astar", "plan_astar", {"heuristic_weight": 1.0}),
    ("dijkstra_lam2", "plan_dijkstra", {"lam": 2.0}),
    ("dijkstra_lam8", "plan_dijkstra", {"lam": 8.0}),
    ("dijkstra_budget", "plan_dijkstra", {"lam": 4.0, "length_budget": "BUDGET"}),
    ("floyd_warshall", "plan_floyd_warshall", {"lam": 4.0}),
    ("prm", "plan_prm", {"n_samples": 120}),
    ("rrt", "plan_rrt", {"max_iter": 3000}),
]
ARM_NAMES = [a[0] for a in ARMS]

FEATURE_NAMES = [
    "obstacle_density", "detour_ratio", "budget_slack", "astar_unsafe", "astar_unsafe_frac", "astar_min_clear",
    "astar_mean_clear", "budget_unsafe", "unsafe_gain", "budget_extra_len", "lam8_len_ratio", "lam8_unsafe",
    "open_space_frac", "mean_clear_free",
]


# ---------------------------------------------------------------- arms and utility
def arm_params(arm: int, budget: int, seed: int) -> dict:
    """Concrete tool parameters for an arm on a given map."""
    name, tool, params = ARMS[arm]
    out = {k: (budget if v == "BUDGET" else v) for k, v in params.items()}
    if tool in ("plan_prm", "plan_rrt"):
        out["seed"] = int(seed)
    return out


def run_arm(arm: int, grid: np.ndarray, clear: np.ndarray, start, goal, budget: int, seed: int) -> list:
    """Run an arm's planner and return its path ([] if none found)."""
    name, tool, _ = ARMS[arm]
    p = arm_params(arm, budget, seed)
    start, goal = tuple(start), tuple(goal)
    if tool == "plan_astar":
        res = astar(grid, start, goal, p["heuristic_weight"], clear)
    elif tool == "plan_dijkstra":
        b = p.get("length_budget")
        res = dijkstra_penalised(grid, start, goal, p["lam"], b, clear, enforce_budget=b is not None)
    elif tool == "plan_floyd_warshall":
        res = floyd_warshall(grid, start, goal, p["lam"], clear)
    elif tool == "plan_prm":
        res = prm(grid, start, goal, n_samples=p["n_samples"], seed=p["seed"])
    else:
        res = rrt(grid, start, goal, max_iter=p["max_iter"], seed=p["seed"])
    return res["path"] if res["found"] else []


def utility(verify: dict, budget: int) -> float:
    """0-10 score from verified numbers only; 0 for an invalid path."""
    if not verify.get("valid"):
        return 0.0
    eff = 10.0 * min(1.0, 1.0 / max(verify["length_ratio_vs_optimal"], 1e-9))
    safety = 10.0 * (0.5 * min(verify["min_clearance"] / SAFETY_MARGIN, 1.0)
                     + 0.5 * max(0.0, 1.0 - verify["cells_below_margin"] / 15.0))
    cons = 10.0 if verify["length"] <= budget else 0.0
    return (0.30 * eff + 0.30 * safety + 0.15 * cons) / 0.75


def score_arms(scenario: dict, grid: np.ndarray, clear: np.ndarray, optimal: int, budget: int) -> np.ndarray:
    """Utility of every arm on one map (the training label)."""
    seed = int(scenario.get("seed", 0))
    out = np.zeros(len(ARMS))
    for a in range(len(ARMS)):
        path = run_arm(a, grid, clear, scenario["start"], scenario["goal"], budget, seed)
        if path:
            out[a] = utility(verify_path(scenario, path, clear, optimal), budget)
    return out


# ---------------------------------------------------------------- features
def _unsafe(path, clear) -> int:
    return sum(1 for c in path[1:-1] if clear[tuple(c)] < SAFETY_MARGIN)


def features(grid: np.ndarray, clear: np.ndarray, start, goal, optimal: int, budget: int) -> np.ndarray:
    """Map descriptors, including cheap probes (A*, the budget-optimal path, one heavy-lambda path)."""
    start, goal = tuple(start), tuple(goal)
    free = grid == 0
    a = astar(grid, start, goal, 1.0, clear)["path"]
    b = dijkstra_penalised(grid, start, goal, 4.0, budget, clear, enforce_budget=True)
    h = dijkstra_penalised(grid, start, goal, 8.0, None, clear)
    interior = [clear[tuple(c)] for c in a[1:-1]] or [clear[tuple(c)] for c in a]
    a_un, b_un = _unsafe(a, clear), _unsafe(b["path"], clear)
    manhattan = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    return np.array([
        1.0 - free.mean(),
        optimal / max(manhattan, 1),
        budget - optimal,
        a_un,
        a_un / max(len(a) - 2, 1),
        min(interior),
        float(np.mean(interior)),
        b_un,
        a_un - b_un,
        b["length"] - optimal,
        h["length"] / max(optimal, 1),
        _unsafe(h["path"], clear),
        float((clear[free] >= SAFETY_MARGIN).mean()),
        float(clear[free].mean()),
    ], dtype=float)


# ---------------------------------------------------------------- model
class Selector:
    """Ensemble of one-hidden-layer tanh MLPs predicting the utility of every arm."""

    def __init__(self, mu, sd, W1, b1, W2, b2, ymu=None):
        self.mu, self.sd, self.W1, self.b1, self.W2, self.b2 = mu, sd, W1, b1, W2, b2

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        Z = (X - self.mu) / self.sd
        outs = [np.tanh(Z @ self.W1[e] + self.b1[e]) @ self.W2[e] + self.b2[e] for e in range(self.W1.shape[0])]
        return np.mean(outs, axis=0)

    def save(self, path: Path = MODEL_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=self.mu, sd=self.sd, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 arms=np.array(ARM_NAMES), features=np.array(FEATURE_NAMES))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "Selector":
        d = np.load(path, allow_pickle=False)
        if list(d["arms"]) != ARM_NAMES or list(d["features"]) != FEATURE_NAMES:
            raise ValueError("model file does not match this code's arms/features; retrain it")
        return cls(d["mu"], d["sd"], d["W1"], d["b1"], d["W2"], d["b2"])


def fit_selector(X: np.ndarray, Y: np.ndarray, *, members: int = 5, hidden: int = 32, epochs: int = 1500,
                 lr: float = 0.01, wd: float = 1e-3, seed: int = 0) -> Selector:
    """Train the ensemble with Adam on full-batch MSE (features standardised, targets in 0-10)."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z, T = (X - mu) / sd, Y / 10.0
    F, K = Z.shape[1], T.shape[1]
    W1s, b1s, W2s, b2s = [], [], [], []
    for m in range(members):
        rng = np.random.default_rng(seed + m)
        W1, b1 = rng.normal(0, 1 / math.sqrt(F), (F, hidden)), np.zeros(hidden)
        W2, b2 = rng.normal(0, 1 / math.sqrt(hidden), (hidden, K)), T.mean(0).copy()
        params = [W1, b1, W2, b2]
        mom = [np.zeros_like(p) for p in params]
        vel = [np.zeros_like(p) for p in params]
        idx = rng.integers(0, len(Z), len(Z))  # bootstrap sample per member
        Zb, Tb = Z[idx], T[idx]
        for t in range(1, epochs + 1):
            H = np.tanh(Zb @ W1 + b1)
            err = (H @ W2 + b2) - Tb
            gO = 2 * err / len(Zb)
            gW2, gb2 = H.T @ gO + wd * W2, gO.sum(0)
            gH = (gO @ W2.T) * (1 - H ** 2)
            gW1, gb1 = Zb.T @ gH + wd * W1, gH.sum(0)
            for i, g in enumerate((gW1, gb1, gW2, gb2)):
                mom[i] = 0.9 * mom[i] + 0.1 * g
                vel[i] = 0.999 * vel[i] + 0.001 * g * g
                params[i] -= lr * (mom[i] / (1 - 0.9 ** t)) / (np.sqrt(vel[i] / (1 - 0.999 ** t)) + 1e-8)
        W1s.append(W1), b1s.append(b1), W2s.append(W2), b2s.append(b2)
    scale = 10.0
    return Selector(mu, sd, np.stack(W1s), np.stack(b1s), np.stack(W2s) * scale, np.stack(b2s) * scale)


# ---------------------------------------------------------------- inference
_CACHED: Optional[Selector] = None


def recommend(scenario: dict, grid, clear, optimal: int, budget: int, model: Optional[Selector] = None) -> dict:
    """Pick the arm with the highest predicted utility. Returns arm, tool, params and all predictions."""
    global _CACHED
    if model is None:
        if _CACHED is None:
            _CACHED = Selector.load()
        model = _CACHED
    grid = np.asarray(grid, dtype=int)
    x = features(grid, clear, scenario["start"], scenario["goal"], optimal, budget)
    pred = model.predict(x)[0]
    best = int(np.argmax(pred))
    return {
        "arm": ARM_NAMES[best], "tool": ARMS[best][1], "params": arm_params(best, budget, int(scenario.get("seed", 0))),
        "predicted_utility": {n: round(float(p), 3) for n, p in zip(ARM_NAMES, pred)},
        "features": {n: round(float(v), 3) for n, v in zip(FEATURE_NAMES, x)},
    }
