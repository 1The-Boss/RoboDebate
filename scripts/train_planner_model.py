"""Generate data, train the planner selector, and report HELD-OUT results.

    python -m scripts.train_planner_model --n-train 800 --n-test 300
    python -m scripts.train_planner_model --n-train 800 --n-test 300 --time-limit 200   # resumable chunks

Train and test maps come from disjoint seed ranges, so the reported numbers are on maps the model never
saw. The dataset (models/dataset.npz) is appended to as it goes, so re-running the same command resumes.
Outputs: models/planner_selector.npz (the model), models/REPORT.md and models/report.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import learned as L  # noqa: E402
from backend.planners import clearance_map, shortest_length  # noqa: E402
from backend.scenario import generate_scenario  # noqa: E402
from shared.constants import LENGTH_BUDGET_RATIO  # noqa: E402

MODELS = Path(__file__).resolve().parent.parent / "models"
DATASET = MODELS / "dataset.npz"
TRAIN_BASE, TEST_BASE = 1_000_000, 9_000_000  # disjoint seed ranges


def make_row(seed: int):
    sc = generate_scenario(seed)
    grid = np.array(sc["grid"])
    clear = clearance_map(grid)
    opt = shortest_length(grid, tuple(sc["start"]), tuple(sc["goal"]))
    budget = math.ceil(LENGTH_BUDGET_RATIO * opt)
    return L.features(grid, clear, sc["start"], sc["goal"], opt, budget), L.score_arms(sc, grid, clear, opt, budget)


def load_dataset():
    if DATASET.exists():
        d = np.load(DATASET)
        return {k: d[k] for k in ("seeds", "X", "Y")}
    return {"seeds": np.zeros(0, dtype=np.int64), "X": np.zeros((0, len(L.FEATURE_NAMES))), "Y": np.zeros((0, len(L.ARMS)))}


def extend_dataset(ds, wanted_seeds, deadline):
    have = set(int(s) for s in ds["seeds"])
    X, Y, S = [ds["X"]], [ds["Y"]], [ds["seeds"]]
    new = 0
    for seed in wanted_seeds:
        if seed in have:
            continue
        if time.time() > deadline:
            break
        x, y = make_row(seed)
        X.append(x[None]), Y.append(y[None]), S.append(np.array([seed], dtype=np.int64))
        new += 1
        if new % 100 == 0:
            print(f"  generated {new} new rows", flush=True)
    out = {"seeds": np.concatenate(S), "X": np.concatenate(X), "Y": np.concatenate(Y)}
    MODELS.mkdir(exist_ok=True)
    np.savez(DATASET, **out)
    return out


def evaluate(model, X, Y):
    pred = model.predict(X)
    pick = pred.argmax(1)
    got = Y[np.arange(len(Y)), pick]
    best_fixed = int(Y.mean(0).argmax())
    oracle = Y.max(1)
    res = {
        "n_test_maps": int(len(Y)),
        "mean_utility": {
            "model_pick": float(got.mean()),
            "oracle_per_map_best": float(oracle.mean()),
            "best_single_fixed_arm": float(Y[:, best_fixed].mean()),
            "best_single_fixed_arm_name": L.ARM_NAMES[best_fixed],
            "random_arm": float(Y.mean()),
        },
        "mean_regret_vs_oracle": float((oracle - got).mean()),
        "pct_maps_within_0.05_of_oracle": float(((oracle - got) <= 0.05).mean() * 100),
        "arm_mean_utility": {n: float(Y[:, i].mean()) for i, n in enumerate(L.ARM_NAMES)},
        "arm_oracle_win_share_pct": {n: float((Y[:, i] >= oracle - 1e-9).mean() * 100) for i, n in enumerate(L.ARM_NAMES)},
        "model_pick_share_pct": {n: float((pick == i).mean() * 100) for i, n in enumerate(L.ARM_NAMES)},
        "pred_vs_true_rmse": float(np.sqrt(((pred - Y) ** 2).mean())),
        "headroom_oracle_minus_best_fixed": float(oracle.mean() - Y[:, best_fixed].mean()),
    }
    gain = res["mean_utility"]["model_pick"] - res["mean_utility"]["best_single_fixed_arm"]
    res["model_gain_over_best_fixed"] = float(gain)
    # paired bootstrap on the per-map difference model - best fixed
    diff = got - Y[:, best_fixed]
    rng = np.random.default_rng(0)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    res["gain_95ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return res


def write_report(res, n_train):
    mu = res["mean_utility"]
    lines = [
        "# Planner selector: held-out results", "",
        f"Trained on {n_train} generated maps, evaluated on {res['n_test_maps']} maps from a disjoint seed range.",
        "Utility is the verified part of the judge rubric (path efficiency 0.30, safety margin 0.30, constraint adherence 0.15), scaled to 0-10.", "",
        "| Strategy | Mean utility |", "|---|---|",
        f"| Oracle (best arm per map, uses hindsight) | {mu['oracle_per_map_best']:.3f} |",
        f"| **Learned selector** | **{mu['model_pick']:.3f}** |",
        f"| Best single fixed arm ({mu['best_single_fixed_arm_name']}) | {mu['best_single_fixed_arm']:.3f} |",
        f"| Random arm | {mu['random_arm']:.3f} |", "",
        f"Gain of the selector over the best fixed arm: {res['model_gain_over_best_fixed']:+.3f} (95% bootstrap CI {res['gain_95ci'][0]:+.3f} to {res['gain_95ci'][1]:+.3f}).",
        f"Headroom (oracle minus best fixed arm): {res['headroom_oracle_minus_best_fixed']:.3f}. The selector can never gain more than this.",
        f"Selector is within 0.05 of the oracle on {res['pct_maps_within_0.05_of_oracle']:.1f}% of maps.", "",
        "| Arm | Mean utility | Best (or tied) on % of maps | Picked by selector % |", "|---|---|---|---|",
    ]
    for n in L.ARM_NAMES:
        lines.append(f"| {n} | {res['arm_mean_utility'][n]:.3f} | {res['arm_oracle_win_share_pct'][n]:.1f} | {res['model_pick_share_pct'][n]:.1f} |")
    MODELS.mkdir(exist_ok=True)
    (MODELS / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (MODELS / "report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--time-limit", type=float, default=240.0, help="seconds spent generating data per run")
    ap.add_argument("--members", type=int, default=5)
    args = ap.parse_args()

    deadline = time.time() + args.time_limit
    ds = load_dataset()
    train_seeds = list(range(TRAIN_BASE, TRAIN_BASE + args.n_train))
    test_seeds = list(range(TEST_BASE, TEST_BASE + args.n_test))
    ds = extend_dataset(ds, train_seeds + test_seeds, deadline)
    have = set(int(s) for s in ds["seeds"])
    if not (set(train_seeds) <= have and set(test_seeds) <= have):
        missing = len((set(train_seeds) | set(test_seeds)) - have)
        print(f"Dataset incomplete ({missing} maps missing). Run the same command again to resume.")
        return
    seeds = ds["seeds"]
    tr = np.isin(seeds, train_seeds)
    te = np.isin(seeds, test_seeds)
    model = L.fit_selector(ds["X"][tr], ds["Y"][tr], members=args.members)
    model.save()
    write_report(evaluate(model, ds["X"][te], ds["Y"][te]), int(tr.sum()))


if __name__ == "__main__":
    main()
