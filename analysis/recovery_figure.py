"""Plot closed-loop model swapping and the lead time of physical irreversibility."""

from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    results = json.loads((root / "recovery.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35), layout="constrained")
    dark, blue, orange = "#254362", "#4C8490", "#AB472A"

    data = results["Q02"]["inverted_pendulum"]["old_to_full"]["failure"]
    modes = ("old_old", "new_old", "old_new", "new_new")
    observed = np.array([data[m]["mean"] for m in modes]) * 100
    limits = np.asarray([data[m]["bootstrap_ci95"] for m in modes]).T * 100
    xpos = np.arange(len(modes))
    ax = axes[0]
    ax.bar(xpos, observed, yerr=[observed - limits[0], limits[1] - observed], capsize=3,
           color=[dark, blue, orange, orange], width=.63)
    ax.set_xticks(xpos, ["Old / old", "New / old", "Old / new", "New / new"])
    ax.set_xlabel("Search model / scoring model")
    ax.set_ylabel("24-step failure (%)")
    ax.set_ylim(0, 100)
    ax.set_title("A   InvertedPendulum model swapping", loc="left", fontweight="bold")

    timing = results["Q03"]["cartpole"]["ft"]
    leads = Counter(timing["lead_steps"])
    bins = np.arange(max(leads) + 1)
    ax = axes[1]
    ax.bar(bins, [leads[t] for t in bins], color=[orange if t < 2 else blue for t in bins], width=.67)
    ax.set_xticks(bins)
    ax.set_xlabel("Steps from loss of a viable continuation to failure")
    ax.set_ylabel("Initially viable trials that failed")
    ax.set_title("B   CartPole loss of recovery before failure", loc="left", fontweight="bold")
    total, early = timing["counts"]["entered_unrecoverable"], timing["counts"]["lead_ge_2"]
    ax.set_ylim(0, max(leads.values()) * 1.27)
    ax.text(.96, .92, f"{total} failed trials\n{early} had at least two steps of lead time", ha="right", va="top",
            transform=ax.transAxes, fontsize=9.5)

    for ax in axes:
        ax.grid(axis="y", color="#E0E0E0", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(root / "recovery_findings.png", dpi=185)


if __name__ == "__main__":
    main()
