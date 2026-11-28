"""Render the paired results for short world-model updates."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize import seed_summary


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())["table"]


def points(axis, stats, positions, color, multiplier=1):
    means = [x["mean"] * multiplier for x in stats]
    bounds = np.array([x["bootstrap_ci95"] for x in stats]) * multiplier
    axis.errorbar(means, positions, xerr=[means - bounds[:, 0], bounds[:, 1] - means],
                  fmt="o", color=color, capsize=3, markersize=6, lw=1.5)
    axis.axvline(0, ls="--", linewidth=0.9, color="#94a1b2", zorder=0)
    axis.grid(axis="x", linewidth=0.5, alpha=0.3)
    axis.set_yticks(positions, ["Point mass", "Coupled pendulum", "MuJoCo Reacher"])
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)


def main():
    indexed = {(r["family"], r["method"]): r for r in read("adaptation") + read("reacher")}
    environments = ("point", "pendulum", "reacher")
    guard = [indexed[e, "propagate"] for e in environments]
    control = [indexed[e, "scale_error"] for e in environments]
    harm = [x["paired_harm_vs_scale_error"] for x in guard]
    closed = []
    for row, baseline in zip(guard, control):
        m = np.asarray(row["metrics"]["mpc_final"]["values"])
        b = np.asarray(baseline["metrics"]["mpc_final"]["values"])
        closed.append(seed_summary((m - b) / b))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True,
                                     layout="constrained")
    points(left, harm, np.arange(3), "#146e91", 100)
    points(right, closed, np.arange(3), "#a34f34", 100)
    left.invert_yaxis()
    left.set_title("Fixed candidate actions", loc="left", weight="semibold")
    right.set_title("Adaptive search in closed loop", loc="left", weight="semibold")
    left.set_xlabel("Change in harmful flips (percentage points)")
    right.set_xlabel("Relative change in terminal cost (%)")
    fig.suptitle("Change versus an update scaled to match adaptation error", weight="semibold")
    fig.savefig(ROOT / "fixed_vs_closed_loop.png", dpi=220)


if __name__ == "__main__":
    main()
