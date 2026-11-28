"""Lay out six verified PushT frames for a matched takeover example."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


FRAMES = ("start", "original-25", "original-50", "goal", "updated-25", "updated-50")
TEXT = {
    "en": ("Same starting scene", "Original model moves first", "Original model finishes the job",
           "Same target picture", "Updated model moves first", "Original model takes over, but falls short"),
    "zh": ("同一个起点", "前 25 步用原模型", "后半段用原模型，成功",
           "同一个目标画面", "前 25 步用更新模型", "还给原模型接管，仍然失败"),
}


def draw(source, destination, language):
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.46), layout="constrained")
    colors = ("#566672", "#30715E", "#30715E", "#566672", "#AB472A", "#AB472A")
    for ax, frame, text, color in zip(axes.flat, FRAMES, TEXT[language], colors):
        ax.imshow(plt.imread(source / f"{frame}.png"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(text, fontsize=10, color=color, pad=4)
        for border in ax.spines.values():
            border.set_color(color)
            border.set_linewidth(.9)
    fig.savefig(destination, dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chinese-font", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / "analysis" / "pusht_story"
    font_manager.fontManager.addfont(str(args.chinese_font))
    family = font_manager.FontProperties(fname=str(args.chinese_font)).get_name()
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        draw(source, root / "paper" / "figures" / "takeover_story_en.pdf", "en")
        with matplotlib.rc_context({"font.family": [family, "DejaVu Sans"]}):
            draw(source, root / "paper" / "figures" / "takeover_story_zh.pdf", "zh")
