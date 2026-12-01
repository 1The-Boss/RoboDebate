"""Matplotlib helpers (owned by A). Used for debugging, the demo and the README figures."""
from __future__ import annotations

from typing import Optional

import numpy as np


def plot_scenario(scenario: dict, paths: Optional[dict[str, list]] = None, ax=None, title: Optional[str] = None):
    """Draw the grid (obstacles dark) with optional labelled paths, e.g. {"A* (efficiency)": [...]}."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    grid = np.asarray(scenario["grid"])
    ax.imshow(grid, cmap="Greys", vmin=0, vmax=1.6, origin="upper")
    for (label, path), color in zip((paths or {}).items(), ["tab:blue", "tab:green", "tab:red", "tab:orange"]):
        if path:
            ys, xs = zip(*path)
            ax.plot(xs, ys, "-o", ms=3, lw=2, color=color, label=label)
    sr, sc = scenario["start"]
    gr, gc = scenario["goal"]
    ax.plot(sc, sr, "s", color="limegreen", ms=10, label="start")
    ax.plot(gc, gr, "*", color="gold", ms=14, label="goal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or scenario["scenario_id"])
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    return ax
