"""Plot closed-loop model swapping and the lead time of physical irreversibility."""

from collections import Counter
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


LABELS = {
    "en": ("Old / old", "New / old", "Old / new", "New / new", "Proposal model / scoring model",
           "24-step failure (%)", "A   InvertedPendulum model swapping",
           "Steps from loss of a viable continuation to failure", "Initially viable trials that failed",
           "B   CartPole loss of recovery before failure", "{total} failed trials\n{early} had at least two steps of lead time"),
    "zh": ("旧 / 旧", "新 / 旧", "旧 / 新", "新 / 新", "提案模型 / 评分模型",
           "24 步控制失败率（%）", "A   InvertedPendulum 的模型互换",
           "从失去可行后续到物理失败的步数", "初始可行但最终失败的试次数",
           "B   CartPole 的恢复机会何时丧失", "{total} 个试次失败\n其中 {early} 个提前至少两步失去恢复机会"),
}


def draw(results, language, output):
    ticks = LABELS[language][:4]
    search, failure, title_a, steps, trials, title_b, note = LABELS[language][4:]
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
    ax.set_xticks(xpos, ticks)
    ax.set_xlabel(search)
    ax.set_ylabel(failure)
    ax.set_ylim(0, 100)
    ax.set_title(title_a, loc="left", fontweight="bold")

    timing = results["Q03"]["cartpole"]["ft"]
    leads = Counter(timing["lead_steps"])
    bins = np.arange(max(leads) + 1)
    ax = axes[1]
    ax.bar(bins, [leads[t] for t in bins], color=[orange if t < 2 else blue for t in bins], width=.67)
    ax.set_xticks(bins)
    ax.set_xlabel(steps)
    ax.set_ylabel(trials)
    ax.set_title(title_b, loc="left", fontweight="bold")
    total, early = timing["counts"]["entered_unrecoverable"], timing["counts"]["lead_ge_2"]
    ax.set_ylim(0, max(leads.values()) * 1.27)
    ax.text(.96, .92, note.format(total=total, early=early), ha="right", va="top",
            transform=ax.transAxes, fontsize=9.5)

    for ax in axes:
        ax.grid(axis="y", color="#E0E0E0", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(output, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-font", type=Path, help="CJK font for the bilingual vector figures")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    results = json.loads((root / "recovery.json").read_text(encoding="utf-8"))
    draw(results, "en", root / "recovery_findings.png")
    if args.paper_font:
        output = root.parent / "paper" / "figures"
        output.mkdir(parents=True, exist_ok=True)
        font_manager.fontManager.addfont(str(args.paper_font))
        family = font_manager.FontProperties(fname=str(args.paper_font)).get_name()
        with matplotlib.rc_context({"pdf.fonttype": 42}):
            draw(results, "en", output / "recovery_en.pdf")
            with matplotlib.rc_context({"font.family": [family, "DejaVu Sans"]}):
                draw(results, "zh", output / "recovery_zh.pdf")


if __name__ == "__main__":
    main()
