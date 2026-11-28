"""Render an English double-column method figure with measured rollout traces."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "method_replay"
FONT_PATH = Path("C:/Windows/Fonts")
NAVY = "#151515"
SUBDUED = "#202020"
GRAY = "#757575"
LIGHT = "#D4D4D4"
TEAL = "#222222"
RUST = "#444444"
BLUE = "#505050"


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=(11.25, 3.84))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(0, 11.25), ylim=(-.80, 3.04), aspect="equal")
    ax.axis("off")
    data = json.loads((ASSETS / "record.json").read_text(encoding="utf-8"))

    def label(x, y, s, size=11.5, color=NAVY, align="left", style="times.ttf"):
        ax.text(x, y, s, ha=align, va="center", color="#131313", zorder=7,
                fontproperties=FontProperties(fname=FONT_PATH / style, size=size))

    def line(xs, ys, color, width=1, style="-"):
        ax.plot(xs, ys, color=color, lw=width, ls=style, solid_capstyle="round", zorder=3)

    def arrow(start, end, color=GRAY, rad=0, size=9):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=size,
                                     lw=1.2, color=color, connectionstyle=f"arc3,rad={rad}",
                                     shrinkA=0, shrinkB=0, zorder=6))

    def block(x, y, w, h, color, radius=.075):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                   fc=color, ec="none", zorder=1))

    panels = [(.20, 2.74, "(a)  Retain old dynamics", BLUE),
              (3.13, 3.47, "(b)  Identify from motion", TEAL),
              (6.80, 4.23, "(c)  Plan and execute", RUST)]
    for x, w, heading, color in panels:
        label(x, 2.88, heading, 15.2, color, style="timesbd.ttf")
        line([x, x+w], [2.72, 2.72], color, 1.45)
    for x in (3.04, 6.70):
        line([x,x], [.43,2.58], LIGHT, .75)

    photo = Image.open(ASSETS / "b601_pusht_6s.png").convert("RGB")
    w, h = photo.size
    photo = photo.crop((int(w*.30), int(h*.02), int(w*.98), int(h*.82)))
    ax.imshow(np.asarray(photo), extent=(.22, 1.82, 1.50, 2.55), zorder=2, interpolation="lanczos")
    label(.23, 1.35, "Physical PushT, published example", 8.9, SUBDUED, style="timesi.ttf")
    label(2.38, 2.40, "RGB + actions", 11, BLUE, "center")
    arrow((2.38, 2.27), (2.38, 2.04), BLUE)
    label(2.38, 1.92, r"$F(E(o),A_i a)$", 13.3, BLUE, "center")
    label(2.38, 1.67, r"Fit $A_i$ only", 10.5, BLUE, "center")

    bank = np.asarray(data["adapters"])
    cm = mpl.colors.LinearSegmentedColormap.from_list("adapter", ["#BBBBBB","#F1F1F1","#535353"])
    for i, matrix in enumerate(bank):
        x = .33 + .65*i
        for row in range(2):
            for col in range(2):
                tone = cm((np.clip(matrix[row,col],-1.4,1.4)+1.4)/2.8)
                ax.add_patch(Rectangle((x+.174*col, .73+.174*(1-row)), .165, .165, fc=tone, ec="none", zorder=3))
        label(x+.166, .57, rf"$A_{i}$", 11.5, BLUE, "center")
    arrow((2.69, .90), (3.23, .90), BLUE)

    label(3.23, 2.52, r"$o_0$", 13, TEAL)
    label(6.49, 2.52, r"$o_5$", 13, TEAL, "right")
    line([3.56,4.15],[2.51,2.51],TEAL,1.2)
    arrow((5.66, 2.51), (6.16, 2.51), TEAL)
    block(4.16, 2.38, 1.49, .25, "#F1F1F1")
    label(4.90, 2.51, "Same five actions", 10.8, TEAL, "center")
    error = np.asarray(data["errors"])
    cap = error[0] - data["cutoff"]
    peak = max(error)*1.19
    base = 1.066
    height = .87
    label(3.24, 2.12, r"$e_i=\mathrm{MSE}(\hat z_i,E(o_5))$", 11.9, TEAL)
    label(6.52, 2.12, "Measured", 9.6, SUBDUED, "right", "timesi.ttf")
    line([3.30,6.48], [base,base], LIGHT, .9)
    x_positions = np.linspace(3.62, 5.89, 4)
    for i, (x, err) in enumerate(zip(x_positions, error)):
        color = TEAL if i == data["selected"] else "#A3A3A3"
        bar = height*err/peak
        block(x-.182, base, .36, bar, color, radius=.023)
        label(x, base+bar+.115, f"{err:.3f}", 9.0, NAVY, "center")
        label(x, .91, rf"$A_{i}$", 10.9, color, "center")
    cutoff_line = base + height*cap/peak
    line([3.27,6.12],[cutoff_line,cutoff_line], RUST, 1.05, "--")
    label(6.19, cutoff_line, r"$e_0-\tau$", 9.8, RUST)
    block(3.20, .45, 3.35, .28, "#F1F1F1")
    label(3.31, .59, r"Switch if $e_0-\min_{i>0}e_i>\tau$", 10.6, TEAL)
    label(6.40, .59, r"Use $A_3$", 11.2, TEAL, "right", "timesbd.ttf")

    label(6.90, 2.48, r"Current RGB + goal", 10.7, RUST)
    arrow((8.22, 2.47), (8.46,2.47), RUST)
    label(9.16, 2.48, r"CEM with $A_3$", 11.4, RUST, "center", "timesbd.ttf")
    arrow((9.75, 2.47), (10.04,2.47), RUST)
    label(10.45, 2.48, "Execute", 10.7, RUST, "center")
    arrow((10.83, 2.60), (7.58, 2.60), RUST, rad=.026, size=8)

    original = np.asarray(data["traces"]["original"]["positions"])
    selected = np.asarray(data["traces"]["selected"]["positions"])
    trace = fig.add_axes([7.25/11.25, 1.74/3.84, 3.43/11.25, 1.12/3.84])
    trace.spines[["top", "right"]].set_visible(False)
    trace.spines[["left", "bottom"]].set_color("#B6B6B6")
    trace.tick_params(axis="both", length=2.3, colors=SUBDUED, labelsize=7.7, pad=1.6)
    trace.axvspan(.5, 5.5, color="#EAEAEA", zorder=0)
    trace.axvline(5.5, color="#9C9C9C", lw=1, ls=":")
    trace.plot(np.arange(len(original))+1, original[:,1], color=GRAY, ls="--", lw=1.25)
    trace.plot(np.arange(len(selected))+1, selected[:,1], color=TEAL, lw=2.0)
    trace.scatter([len(selected)], [selected[-1,1]], color=TEAL, marker="o", s=22, zorder=4)
    trace.scatter([len(original)], [original[-1,1]], color=GRAY, marker="x", s=20, zorder=4)
    trace.set_xlim(.5, 51)
    trace.set_xticks([5, 15, 28, 40, 50])
    trace.set_ylabel("Elbow (rad)", color=SUBDUED, labelpad=3, fontproperties=FontProperties(fname=FONT_PATH/"times.ttf", size=9))
    label(8.96, .71, "Control step", 9.2, SUBDUED, "center")
    label(6.95, 2.24, "Paired Reacher rollout", 11.5, style="timesbd.ttf")
    label(11.00, 2.24, "Same first 5 steps", 9.4, SUBDUED, "right")
    line([7.12,7.35],[.54,.54], TEAL, 1.9)
    label(7.43, .54, r"$A_3$ reached goal", 10.5, TEAL)
    line([9.06,9.30],[.54,.54], GRAY, 1.25, "--")
    label(9.39, .54, r"$A_0$ timed out", 10.5, GRAY)

    block(.20,-.45,10.83,.77,"#F4F4F4")
    line([3.04,3.04],[-.41,.27],"#BDBDBD",.75)
    line([6.70,6.70],[-.41,.27],"#BDBDBD",.75)
    label(.32,.18,"Optimize only the adapter",11.1,style="timesbd.ttf")
    label(.32,-.065,r"$\mathcal{L}_{i}=\operatorname{avg}_t\,\mathrm{MSE}(\hat z_{t+5}^{(i)}, E(o_{t+5}))$",10.5)
    label(.32,-.29,r"Freeze $E,F$ and previously fitted adapters.",9.8)
    label(3.25,.18,"Calibrate on held-out old dynamics",11.1,style="timesbd.ttf")
    label(3.25,-.065,r"$\tau=\max\{0,Q_{.95}(e_0-\min_{i>0}e_i)\}$",11)
    label(3.25,-.29,r"Keep $A_0$ when improvement is below threshold.",9.8)
    label(6.92,.18,"Replan with the same adapter",11.1,style="timesbd.ttf")
    label(6.92,-.065,r"Minimize $\|\hat z_H-z_g\|^2$ over action sequences.",10.5)
    label(6.92,-.29,"Simulator checks goal completion within 50 steps.",9.8)
    line([.21,11.04],[-.54,-.54], LIGHT, .75)
    label(.21,-.68,"Photo: LeWAM B601 / ehalicki (Apache-2.0) · Scores and trajectories: our S06 MuJoCo simulation",
          9.25,SUBDUED,style="timesi.ttf")
    fig.savefig(HERE / "visual_method_compact.png", dpi=250)
    fig.savefig(HERE / "visual_method_compact.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
