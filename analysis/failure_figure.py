"""Plot paired changes in closed-loop failure at the chosen adaptation control."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent


def read(name, family):
    return next(row for row in json.loads((ROOT / f"{name}.json").read_text())["table"]
                if row["family"] == family and row["method"] == "viability")


def main():
    failures = (
        ("MuJoCo Inverted Pendulum", read("balance", "inverted_pendulum")["paired_mpc_vs_scale_error"],
         "#126b85"),
        ("CartPole", read("cartpole", "cartpole")["paired_mpc_vs_scale_error"], "#126b85"),
        ("MuJoCo Inverted Pendulum", read("continual_viability", "inverted_pendulum")[
            "paired_differences"]["scale_viability"]["mpc_final"], "#8a4d30"),
        ("CartPole", read("continual_viability", "cartpole")[
            "paired_differences"]["scale_viability"]["mpc_final"], "#8a4d30"),
    )
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 4.5), sharex=True, layout="constrained")
    for ax, title, start in zip(axes, ("One proposed update", "Thirty consecutive update blocks"), (0, 2)):
        for height, (name, row, color) in enumerate(failures[start:start + 2]):
            mean = 100 * row["mean"]
            lo, hi = 100 * np.asarray(row["bootstrap_ci95"])
            ax.errorbar(mean, height, xerr=[[mean - lo], [hi - mean]], marker="o",
                        color=color, capsize=3, markersize=6)
        ax.set_title(title, loc="left", weight="bold")
        ax.axvline(0, ls="--", linewidth=0.9, color="#8b96a4")
        ax.set_yticks([0, 1], [row[0] for row in failures[start:start + 2]])
        ax.set_ylim(1.42, -0.42)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", linewidth=0.6, alpha=0.24)
    axes[1].set_xlabel("Change in 24-step closed-loop failure rate versus matched scaling (pp)")
    fig.savefig(ROOT / "closed_loop_failure.png", dpi=220)


if __name__ == "__main__":
    main()
