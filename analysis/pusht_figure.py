"""Plot the PushT first-plan witness and deployed replanning outcomes."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


LABELS = {
    "en": ("Dataset action replay", "Replan every 25 steps", "Initial 25-step plan",
           "Replan every 5 steps", "Random control", "Goal success (%)"),
    "zh": ("回放数据中的动作", "每 25 步重规划", "只执行首条 25 步计划",
           "每 5 步重规划", "随机控制", "目标成功率（%）"),
}


def plot(values, language, target):
    count = values.shape[-1] * 24
    scores = values.sum(axis=-1) / count
    fig, ax = plt.subplots(figsize=(4.35, 2.55), layout="constrained")
    rows = np.arange(len(values))
    palette = ["#63917E", "#254362", "#75A2B8", "#AB472A", "#7C8187"]
    ax.barh(rows, 100 * scores, height=.58, color=palette, alpha=.9, zorder=2)
    for i, (row, s, color) in enumerate(zip(values, scores, palette)):
        ax.scatter(100 * row / 24, i + np.linspace(-.17, .17, len(row)), s=23, facecolor="white",
                   edgecolor=color, linewidth=1.1, zorder=3)
        ax.text(100 * s + 2.4, i, f"{row.sum()}/{count}", va="center", fontsize=9)
    ax.set_yticks(rows, LABELS[language][:-1], fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 120)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel(LABELS[language][-1])
    ax.invert_yaxis()
    ax.grid(axis="x", linewidth=.7, color="#DCE4E8", zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(target)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chinese-font", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    runs = sorted((root / "runs" / "S02-pusht-data").glob("*/metrics.json"))
    rows = []
    for path in runs:
        run = json.loads(path.read_text(encoding="utf-8"))
        slow, fast = (run["methods"][m] for m in ("stride_25", "stride_5"))
        assert slow["first_plan"] == fast["first_plan"] and len(run["witness"]) == 24
        rows.append([sum(a) for a in (run["witness"], slow["outcomes"], slow["first_plan"],
                                      fast["outcomes"], run["random"])])
    if len(rows) != 4:
        raise RuntimeError("Expected all four completed S02 seeds")
    paths = root / "paper" / "figures"
    font_manager.fontManager.addfont(str(args.chinese_font))
    family = font_manager.FontProperties(fname=str(args.chinese_font)).get_name()
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        plot(np.array(rows).T, "en", paths / "pusht_en.pdf")
        with matplotlib.rc_context({"font.family": [family, "DejaVu Sans"]}):
            plot(np.array(rows).T, "zh", paths / "pusht_zh.pdf")
