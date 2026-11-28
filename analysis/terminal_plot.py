"""Visualize one illustrative pair and the independently measured miss rates."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    ex = json.loads((ROOT.parent / "exports" / "illustration" / "terminal_example.json").read_text())
    raw = json.loads((ROOT / "false_terminal.json").read_text())["table"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.15), layout="constrained")
    ax = axes[0]
    dt = ex["timestep_seconds"]
    times = np.arange(len(ex["safe_angle"])) * dt
    ax.axhspan(-0.20, 0.20, alpha=0.13, color="#89a8a0")
    for angle in (-0.20, 0.20):
        ax.axhline(angle, color="#839690", linewidth=0.8, linestyle="--")
    ax.plot(times, ex["safe_angle"], color="#156a86", label="Stayed in bounds")
    ax.plot(times, ex["crossed_angle"], color="#a34630", label="Failed before the end")
    ax.set_title("Two simulated plans from the same start", loc="left", weight="bold")
    ax.set_xlabel("Simulated time (s)")
    ax.set_ylabel("Pole angle (rad)")
    ax.legend(loc="best", frameon=False, fontsize=9)
    ax = axes[1]
    for family, label, color in (("inverted_pendulum", "MuJoCo", "#156a86"), ("cartpole", "CartPole", "#a34630")):
        rows = [r for r in raw if r["family"] == family]
        x = [r["horizon"] for r in rows]
        y = [r["fraction_given_terminal_safe"] * 100 for r in rows]
        ax.plot(x, y, marker="o", color=color, label=label)
    ax.set_title("Earlier failures that the endpoint misses", loc="left", weight="bold")
    ax.set_xticks([6, 12, 24])
    ax.set_xlabel("Planning horizon (steps)")
    ax.set_ylabel("Misses among terminal-safe paths (%)")
    ax.annotate("111 / 170", xy=(24, 65.29), xytext=(-10, -18), textcoords="offset points",
                ha="right", color="#156a86", fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.5, alpha=0.18)
    fig.savefig(ROOT / "terminal_state_misses.png", dpi=220)


if __name__ == "__main__":
    main()
