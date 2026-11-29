"""Plot audited CW3 learning curves and delayed recovery of lost Hammer trials."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


def main():
    analysis = Path(__file__).resolve().parent
    training = json.loads(analysis.joinpath("cw3_update_freeze_result.json").read_bytes())
    rescues = json.loads(analysis.joinpath("cw3_before_after_takeover.json").read_bytes())
    updated, frozen = (np.asarray(training["arms"][name]["learning_curve"]) for name in ("updated", "frozen"))
    switch = training["switch"] / 1000
    x = updated[:, 0] / 1000
    shared = x <= switch
    if not np.array_equal(frozen[:, 0], updated[:, 0]) or not np.array_equal(updated[shared], frozen[shared]):
        raise ValueError("The feedback runs must begin from the same complete prefix")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 9.8,
        "axes.labelsize": 9.6,
        "axes.titlesize": 10.3,
        "text.color": "#161616",
        "axes.labelcolor": "#161616",
        "xtick.color": "#161616",
        "ytick.color": "#161616",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    ink, teal, slate = "#252525", "#1c6073", "#8b8b8b"
    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.61), sharey=True)
    fig.subplots_adjust(left=.098, right=.984, bottom=.30, top=.86, wspace=.24)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#686868")
        ax.spines[["left", "bottom"]].set_linewidth(.65)
        ax.tick_params(width=.65, length=2.5, pad=3)
        ax.set_ylim(0, 108)
        ax.set_yticks((0, 25, 50, 75, 100))
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#ededed", linewidth=.55)

    panels = ("(a) Retain Hammer", "(b) Learn Push Wall")
    for index, (ax, title) in enumerate(zip(axes[:2], panels), 1):
        ax.set_title(title, loc="left", fontweight="bold", pad=7)
        ax.set_xlim(0, 609)
        ax.set_xticks((0, 150, 300, 450, 600))
        ax.axvline(switch, color="#9a9a9a", linestyle=(0, (2, 2)), linewidth=.8)
        ax.plot(x[shared], 100 * updated[shared, index], color=ink, linewidth=1.25)
        post = x >= switch
        ax.plot(x[post], 100 * updated[post, index], color=teal, linewidth=1.55)
        ax.plot(x[post], 100 * frozen[post, index], color=slate, linewidth=1.4, linestyle=(0, (4, 2)))
        ax.set_xlabel("Training steps (thousands)", labelpad=5)
    axes[0].set_ylabel("Success rate", labelpad=4)

    old = rescues["summary"]["updated"]["200"]
    total = old["reference_success_candidate_failure"]
    takeovers = old["takeover_successes"]
    slots = [0, *map(int, takeovers)]
    counts = [total, *takeovers.values()]
    values = 100 * np.asarray(counts) / total
    ax = axes[2]
    ax.set_title("(c) Rescue lost Hammer trials", loc="left", fontweight="bold", pad=7)
    ax.set_xlim(-8, 188)
    ax.set_xticks((0, 50, 100, 150, 175))
    ax.plot(slots, values, color=teal, linewidth=1.45, marker="o", markersize=3.75, clip_on=False)
    ax.set_xlabel("Takeover step (200-step limit)", labelpad=5)
    ax.text(183, 96, f"{total} paired trials", ha="right", va="top", fontsize=8.3)
    for xpoint, rate, count in zip(slots[1:], values[1:], counts[1:]):
        ax.annotate(f"{count}/{total}", (xpoint, rate), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=8.0)

    lines = [Line2D([0], [0], color=ink, linewidth=1.25, label="Shared first-task training"),
             Line2D([0], [0], color=teal, linewidth=1.55, label="Shared actor updated"),
             Line2D([0], [0], color=slate, linewidth=1.4, linestyle=(0, (4, 2)), label="Shared actor frozen")]
    fig.legend(handles=lines, ncol=3, loc="lower center", bbox_to_anchor=(.5, .012),
               frameon=False, columnspacing=1.5, handlelength=1.6, fontsize=9.1)
    for extension in ("pdf", "png"):
        fig.savefig(analysis / f"cw3_recovery_figure.{extension}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
