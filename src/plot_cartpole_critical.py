"""Plot the four analyses reported in CARTPOLE-CRITICAL-RESULTS.md."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(report, output):
    with open(report, encoding="utf-8") as file:
        stats = json.load(file)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#26364a",
                         "text.color": "#26364a", "axes.edgecolor": "#9caab6"})
    blue, orange, teal, grey = "#2165a9", "#c47137", "#00816d", "#7d8d9f"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=.18, right=.975, top=.90, bottom=.115, wspace=.33, hspace=.53)
    ticks = np.arange(7)
    labels = ["1/64", "1/32", "1/16", "1/8", "1/4", "1/2", "1"]
    steps = [str(2.**i) for i in range(-6, 1)]
    def scale_panel(ax, kind, title):
        levels = [stats[kind]["levels"][a] for a in steps]
        ax.plot(ticks, [r["failed"] for r in levels], "o-", color=blue,
                label="Actual closed-loop failures", lw=2.1)
        ax.plot(ticks, [r["predicted"] for r in levels], "s--", color=orange,
                label=r"Independent $\alpha\widehat{C}(d)$", lw=1.7)
        ax.plot(ticks, [r["S"] for r in levels], "D:", color=teal,
                label="Linear harmful crossings (S)", lw=1.9)
        ax.set(xticks=ticks, xticklabels=labels, xlabel="Fraction of proposed update",
               ylabel="Count / 2,322 old successes", title=title, yscale="log",
               ylim=(3, 600))
        ax.grid(axis="y", alpha=.22)
        ax.legend(loc="upper left", frameon=False, fontsize=8.6)
    scale_panel(axes[0, 0], "fixed", "A  Fixed candidate pools")
    scale_panel(axes[0, 1], "cem", "B  Adaptive CEM search")
    ax = axes[1, 0]
    names = ["scale_mse", "scale_norm", "full", "viability", "critical", "selected"]
    labels = ["MSE-matched shrink", "Norm-matched shrink", "Full SGD",
              "C12 viability", "Critical correction", "Risk-gated choice"]
    positions = np.arange(len(names))
    r = [stats["methods"][k]["risk_pct"][0] for k in names]
    errors = [(stats["methods"][k]["risk_pct"][0]-stats["methods"][k]["risk_pct"][1],
               stats["methods"][k]["risk_pct"][2]-stats["methods"][k]["risk_pct"][0]) for k in names]
    ax.barh(positions, r, color=[grey, grey, grey, "#8caac2", teal, "#6ca998"],
            xerr=np.asarray(errors).T, error_kw=dict(elinewidth=1, capsize=2, ecolor="#374c62"))
    ax.set(yticks=positions, yticklabels=labels, xlabel="Old-success conditional failure (%)",
           title="C  Preservation under continual update")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.22)
    # Annotate the two approximations of physical risk using mutual coverage.
    ax = axes[1, 1]
    f = stats["physical"]["levels"]["1.0"]
    hit = [f["two_fixed"]["tp"], f["two_cem"]["tp"]]
    miss = [f["two_fixed"]["fn"], f["two_cem"]["fn"]]
    uncovered = [0, f["missing_cem"]]
    xx = np.arange(2)
    for data, bottom, color, label in [(hit, np.zeros(2), teal, "Detected"),
        (miss, np.asarray(hit), orange, "Missed, both actions covered"),
        (uncovered, np.asarray(hit)+np.asarray(miss), grey, "Missed, outside coverage")]:
        ax.bar(xx, data, bottom=bottom, color=color, width=.47, label=label)
        for i, val in enumerate(data):
            if val:
                ax.text(i, bottom[i]+val/2, str(val), ha="center", va="center",
                        color="white", fontweight="bold")
    ax.set(xticks=xx, xticklabels=["Fixed pool", "CEM re-search"], ylabel="Physically harmful action switches",
           title="D  Full update on 12-step physical frontier")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax.set_ylim(0, 260)
    fig.suptitle("CartPole | Critical decision margins and closed-loop forgetting",
                 x=.06, ha="left", fontsize=17, fontweight="bold")
    fig.text(.06, .025, "8 C12 training seeds. A–B: pooled test counts; bandwidth 0.003. "
             "C: mean by seed, paired-seed bootstrap percentile intervals.\n"
             "D: 5,314 enriched frontier states; 4,768 old viable first actions, "
             "2,018 with two-action coverage and positive margin.", fontsize=9)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.summary, args.output)
