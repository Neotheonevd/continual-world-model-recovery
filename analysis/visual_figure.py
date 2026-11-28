"""Plot the visual transfer, information, and closed-loop confirmation results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    here = Path(__file__).resolve().parent
    results = json.loads((here / "visual.json").read_text(encoding="utf-8"))
    dark, light, orange = "#203657", "#447C95", "#AC4B25"
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.10)

    ax = axes[0]
    contrasts = [results["V02"][family]["viability_reduction_pp"]["scale"]
                 for family in ("inverted_pendulum", "cartpole")]
    contrasts += [results["V05"][family]["strategies"]["history"]["viability_reduction_pp"]["scale"]
                  for family in ("inverted_pendulum", "cartpole")]
    for i, row in enumerate(contrasts):
        low, high = row["bootstrap_ci95"]
        color = dark if i < 2 else light
        ax.hlines(i, low, high, color=color, linewidth=2)
        ax.scatter(row["mean"], i, color=color, s=37, zorder=3)
    ax.axvline(0, color="#9B9B9B", linewidth=1)
    ax.axvline(3, color="#B6B6B6", linewidth=1, linestyle="--")
    ax.set_yticks(range(4), ["Pendulum · 10 steps", "CartPole · 10 steps",
                            "Pendulum · 12 steps", "CartPole · 12 steps"])
    ax.invert_yaxis()
    ax.set_xlabel("Guard's failure reduction (pp)")
    ax.set_title("A   Visual continual adaptation", loc="left", fontweight="bold")

    ax = axes[1]
    shared = (0, 1, 2, 4, 12)
    gap = results["V09"]["inverted_pendulum"]
    measures = [gap[str(p)]["fraction_jointly_verified"] for p in shared]
    center = np.array([r["mean"] for r in measures]) * 100
    band = np.array([r["bootstrap_ci95"] for r in measures]).T * 100
    ax.errorbar(shared, center, yerr=[center - band[0], band[1] - center],
                color=light, marker="o", lw=1.9, capsize=3)
    ax.set_xticks(shared)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Verified viable starts (%)")
    ax.set_xlabel("Steps before ideal mode revelation")
    ax.set_title("B   Delayed information", loc="left", fontweight="bold")

    ax = axes[2]
    probes = results["V11"]["inverted_pendulum"]
    planning = (("expected", "Expected risk", dark), ("recourse", "Threshold branch", light),
                ("posterior", "Posterior integration", orange))
    for i, (key, label, color) in enumerate(planning):
        rows = [probes[s]["failure"][key] for s in ("0.0", "0.015")]
        means = np.array([r["mean"] for r in rows]) * 100
        bounds = np.array([r["bootstrap_ci95"] for r in rows]).T * 100
        ax.bar(np.arange(2) + (i - 1) * 0.23, means, width=0.20, color=color, label=label,
               yerr=[means - bounds[0], bounds[1] - means], capsize=2)
    ax.set_xticks(range(2), ["0", "0.015"])
    ax.set_ylim(0, 13.5)
    ax.set_ylabel("Closed-loop failure (%)")
    ax.set_xlabel("Added angle readout noise (rad)")
    ax.set_title("C   Planning with future observations", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E2E2E2", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.savefig(here / "visual_findings.png", dpi=185)


if __name__ == "__main__":
    main()
