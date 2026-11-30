"""Build Figure 1 from the matched PushT replay and the held-out Hammer audit."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon
from PIL import Image


INK = "#20272b"
ACCENT = "#246979"
RULE = "#cebb9d"
PANEL = "#f8f6f1"
CROP = (51, 29, 166, 166)
WIDTH, HEIGHT = 6.75, 2.38


def frame(fig, source, name, left, bottom, width):
    height = width * WIDTH / HEIGHT * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
    axis = fig.add_axes((left, bottom, width, height))
    with Image.open(source / f"{name}.png") as screenshot:
        axis.imshow(screenshot.convert("RGB").crop(CROP), interpolation="bilinear")
    axis.set(xticks=[], yticks=[])
    for border in axis.spines.values():
        border.set(color=RULE, linewidth=.65)


def arrow(fig, x1, x2, y, dashed=False):
    fig.add_artist(FancyArrowPatch(
        (x1, y), (x2, y), transform=fig.transFigure, arrowstyle="-|>",
        mutation_scale=6.6, linewidth=.8, color=ACCENT if dashed else INK,
        linestyle="--" if dashed else "-",
    ))


def panel(fig, left, right):
    bottom, top = .004, .992
    dx, dy = .009, .024
    vertices = [(left + dx, bottom), (right - dx, bottom), (right, bottom + dy),
                (right, top - dy), (right - dx, top), (left + dx, top),
                (left, top - dy), (left, bottom + dy)]
    fig.add_artist(Polygon(vertices, transform=fig.transFigure, facecolor=PANEL,
                           edgecolor=RULE, linewidth=.7, zorder=-1))
    fig.add_artist(Line2D([left, right], [.880, .880], color=RULE, linewidth=.65,
                          transform=fig.transFigure))


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "analysis" / "pusht_story"
    replay = json.loads((source / "record.json").read_bytes())
    if (replay["first_half_models"] != ["frozen", "ft"] or replay["second_half_model"] != "frozen"
            or replay["old_goal_completed"] != [True, False]):
        raise ValueError("The verified replay no longer matches the two displayed outcomes.")
    audit = json.loads((root / "analysis" / "cw3_before_after_takeover.json").read_bytes())
    outcome = audit["summary"]["updated"]["200"]
    points = sorted((int(step), count) for step, count in outcome["takeover_successes"].items())
    total = outcome["reference_success_candidate_failure"]
    if any(not 0 <= count <= total for _, count in points):
        raise ValueError("Invalid rescue counts.")

    with plt.rc_context({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8.1, "mathtext.fontset": "stix", "pdf.fonttype": 42, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    }):
        fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
        for left, right, title in ((.003, .207, "(a) Shared PushT trial"),
                                   (.215, .687, "(b) Paired controller swap"),
                                   (.695, .997, "(c) Rescue by takeover step")):
            panel(fig, left, right)
            fig.text((left + right) / 2, .931, title, ha="center", va="center",
                     fontsize=9.3, fontweight="bold")

        for name, y, text in (("start", .484, "Start"), ("goal", .073, "Goal")):
            frame(fig, source, name, .025, y, .099)
            fig.text(.138, y + .166, text, va="center", fontsize=8.6)

        fig.text(.391, .835, "Step 25", ha="center", fontsize=8.5)
        fig.text(.558, .835, "Step 50", ha="center", fontsize=8.5)
        for label, y, prefix, result in (
            ("Reference", .455, "original", "Success"),
            ("Updated", .072, "updated", "Failure"),
        ):
            frame(fig, source, f"{prefix}-25", .337, y, .107)
            frame(fig, source, f"{prefix}-50", .504, y, .107)
            center = y + .180
            fig.text(.226, center + .038, label, va="center", fontsize=8.2)
            fig.text(.226, center - .036, "prefix", va="center", fontsize=7.8)
            arrow(fig, .303, .333, center)
            arrow(fig, .452, .498, center, dashed=True)
            fig.text(.619, center, result, va="center", fontsize=7.6, fontweight="bold")

        arrow(fig, .369, .396, .035, dashed=True)
        fig.text(.404, .035, "Shared reference continuation", va="center", fontsize=7.2)

        fig.text(.704, .835, f"Hammer  |  {total} regressions", fontsize=8.3)
        ax = fig.add_axes((.757, .208, .224, .554), facecolor=PANEL)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#666e73", linewidth=.65)
        ax.tick_params(length=2.6, width=.6, labelsize=7.6, pad=2.5)
        ax.set(xlim=(18, 185), ylim=(-.8, 28), xticks=(25, 50, 100, 150, 175), yticks=(0, 10, 20),
               xlabel="Reference takeover step", ylabel="Trials rescued")
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e8ecee", linewidth=.6)
        steps, counts = zip(*points)
        ax.plot(steps, counts, color=ACCENT, marker="o", markersize=3, linewidth=1.35, zorder=3)
        for step, count in points:
            ax.annotate(str(count), (step, count), xytext=(1, 4), textcoords="offset points",
                        ha="center", fontsize=7.6)
        fig.savefig(root / "paper" / "figures" / "motivation.pdf", dpi=300,
                    metadata={"Title": "Paired controller takeovers"})
        fig.savefig(root / "paper" / "figures" / "motivation.png", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    main()
