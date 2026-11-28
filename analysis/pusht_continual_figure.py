"""Plot independently replayed recovery and matched controller takeovers."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


LANG = {
    "en": {"methods": ("Frozen", "Fine-tuning", "Replay", "Interference replay", "Old-only update"),
           "cuts": ("Frozen / frozen", "Updated / frozen", "Frozen / updated", "Updated / updated"),
           "x": "Old dynamics success (%)", "y": "New dynamics success (%)", "swap": "Old dynamics success (%)",
           "a": "A   Retention and adaptation", "b": "B   Model during first and second half"},
    "zh": {"methods": ("冻结", "顺序微调", "均匀回放", "干扰回放", "同域更新"),
           "cuts": ("冻结 / 冻结", "更新 / 冻结", "冻结 / 更新", "更新 / 更新"),
           "x": "旧动力学成功率（%）", "y": "新动力学成功率（%）", "swap": "旧目标成功率（%）",
           "a": "A   旧任务保持与新任务适应", "b": "B   前半段与后半段的模型互换"},
}


def estimate(summary):
    mean = summary["mean"] * 100
    bounds = np.asarray(summary["bootstrap_ci95"]) * 100
    return mean, bounds


def draw(record, language, output):
    language = LANG[language]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    colors = ("#264462", "#AB472A", "#63917E", "#447685", "#78818D")
    methods = ("frozen", "ft", "er", "mir", "in_domain")
    text_offsets = ((-1, 4), (2, 3), (2, 3), (2, -5), (-3, -5))
    for m, label, color, (dx, dy) in zip(methods, language["methods"], colors, text_offsets):
        x, xi = estimate(record["methods"][m]["old"]["success"])
        y, yi = estimate(record["methods"][m]["new"]["success"])
        a.errorbar(x, y, xerr=[[x-xi[0]], [xi[1]-x]], yerr=[[y-yi[0]], [yi[1]-y]], fmt="o",
                   color=color, capsize=2.5, markersize=5.5, linewidth=1.1)
        a.text(x + dx, y + dy, label, ha="left", fontsize=9)
    a.set(xlabel=language["x"], ylabel=language["y"], xlim=(0, 103), ylim=(21, 70))

    keys = ("frozen_frozen", "ft_frozen", "frozen_ft", "ft_ft")
    heights, intervals = zip(*(estimate(record["takeover"][key]["success"]) for key in keys))
    bounds = np.asarray(intervals).T
    indices = np.arange(len(keys))
    b.bar(indices, heights, width=.61, color=(colors[0], colors[1], colors[3], colors[1]),
          yerr=[heights-bounds[0], bounds[1]-heights], capsize=3)
    for i, key in enumerate(keys):
        count = record["takeover"][key]["successes"]
        b.text(i, heights[i] * .5, str(count), ha="center", va="center", color="white", fontweight="semibold")
    b.set(ylabel=language["swap"], ylim=(0, 100))
    b.set_xticks(indices, language["cuts"], fontsize=8.5)
    for ax, title in ((a, language["a"]), (b, language["b"])):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chinese-font", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = json.loads((root / "analysis" / "pusht_continual.json").read_text(encoding="utf-8"))["S03-pusht-continual"]
    paths = root / "paper" / "figures"
    font_manager.fontManager.addfont(str(args.chinese_font))
    family = font_manager.FontProperties(fname=str(args.chinese_font)).get_name()
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        draw(result, "en", paths / "continual_pusht_en.pdf")
        with matplotlib.rc_context({"font.family": [family, "DejaVu Sans"]}):
            draw(result, "zh", paths / "continual_pusht_zh.pdf")
