"""Draw the benchmark and recovery-aware update overview from recorded trials."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

from benchmark_overview_scenes import render_benchmark


INK = "#251f17"
MUTED = "#5f503c"
ACCENT = "#9d552f"
TEAL = "#315e62"
RULE = "#be965e"
PAPER = "#fff5e4"
TASKS = ("CartPole", "Acrobot", "TwoRoom", "PushT", "Reacher")


def line(fig, a, b, color=RULE, width=.60, dashed=False):
    fig.add_artist(Line2D([a[0],b[0]], [a[1],b[1]], transform=fig.transFigure,
                          color=color, linewidth=width, linestyle="--" if dashed else "-"))


def box(fig, x, y, width, height, color=PAPER, edge=RULE, z=-1):
    fig.add_artist(Rectangle((x,y),width,height,transform=fig.transFigure,
                             facecolor=color,edgecolor=edge,linewidth=.66,zorder=z))


def panel(fig, x, width, label):
    box(fig,x,.013,width,.414)
    fig.text(x+.015,.389,label,fontweight="bold",fontsize=9.5,va="center")
    line(fig,(x+.015,.360),(x+width-.015,.360),ACCENT)


def arrow(fig, a, b, color=MUTED, dashed=False):
    fig.add_artist(FancyArrowPatch(a,b,transform=fig.transFigure,arrowstyle="-|>",
                                  mutation_scale=6.8,shrinkA=0,shrinkB=0,color=color,
                                  linewidth=.90,linestyle="--" if dashed else "-"))


def benchmark(fig, root):
    manifest = json.loads((root/"benchmark/v1/MANIFEST.json").read_text(encoding="utf8"))
    settings = sum(len(task["profiles"]) for task in manifest["tasks"].values())
    image = render_benchmark(task.lower() for task in TASKS)
    ax = fig.add_axes((.006,.521,.988,.467),zorder=-1)
    ax.imshow(image[39:420],aspect="auto")
    ax.set_axis_off()
    box(fig,.006,.446,.988,.541,color="none",z=1)
    fig.text(.029,.945,"A. RECOVERY BENCHMARK",fontweight="bold",fontsize=15.8,va="center")
    fig.text(.969,.948,f'{manifest["total_scenes"]:,} scenes   /   {manifest["total_test_scenes"]:,} held out',
             color=ACCENT,fontsize=11.3,fontweight="bold",va="center",ha="right")
    fig.text(.969,.911,f"{settings} dynamics settings · three deadlines each",fontsize=8.2,va="center",ha="right")
    box(fig,.006,.446,.988,.084)
    for i,task in enumerate(TASKS):
        fig.text(.105+.1975*i,.488,task,ha="center",va="center",fontsize=9.1,fontweight="bold")
    for x in (.204,.4015,.599,.7965):
        line(fig,(x,.468),(x,.506),RULE,.5)


def takeover(fig, root):
    trial=json.loads((root/"analysis/pusht_story/record.json").read_bytes())
    if (trial["first_half_models"]!=["frozen","ft"] or trial["second_half_model"]!="frozen"
            or trial["old_goal_completed"]!=[True,False]):
        raise ValueError("The diagram requires the verified paired PushT trial.")
    panel(fig,.006,.369,"B. MATCHED TAKEOVER")
    for x,label in ((.066,"Start"),(.240,"Switch at 25"),(.333,"Step 50")):
        fig.text(x,.316,label,ha="center",va="center",fontsize=8.2)
    for y,label,result,color in ((.224,"Reference","Success",TEAL),(.126,"Updated","Failure",ACCENT)):
        line(fig,(.066,.175),(.115,y),color,.85)
        arrow(fig,(.115,y),(.224,y),color)
        arrow(fig,(.241,y),(.299,y),TEAL,dashed=True)
        fig.text(.167,y+.017,label,ha="center",va="bottom",fontsize=8.4)
        fig.text(.331,y,result,ha="center",va="center",fontsize=8.3,fontweight="bold",color=color)
    fig.add_artist(Line2D([.066],[.175],transform=fig.transFigure,marker="o",color=MUTED,
                          markersize=3.7,linestyle=""))
    arrow(fig,(.044,.059),(.083,.059),TEAL,dashed=True)
    fig.text(.094,.059,"Same reference continuation",va="center",fontsize=8.2)


def intervention(fig):
    panel(fig,.383,.276,"C. BOUNDED UPDATE")
    fig.text(.398,.316,"Risk from archived continuations",va="center",fontsize=8.0)
    box(fig,.402,.105,.234,.073,color="#eadfc7",edge="none",z=-.6)
    line(fig,(.404,.178),(.635,.178),RULE,.70,dashed=True)
    arrow(fig,(.427,.122),(.592,.267),ACCENT)
    arrow(fig,(.427,.122),(.592,.178),TEAL)
    arrow(fig,(.592,.260),(.592,.187),MUTED,dashed=True)
    fig.text(.597,.270,r"$\Delta$",va="center",fontsize=9.8,color=ACCENT)
    fig.text(.598,.164,r"$\Delta^*$",va="center",fontsize=9.8,color=TEAL)
    fig.text(.520,.059,"Bounded correction",ha="center",va="center",fontsize=8.2)


def results(fig, root):
    audit=json.loads((root/"analysis/cw3_before_after_takeover.json").read_bytes())
    data=audit["summary"]["updated"]["200"]
    total=data["reference_success_candidate_failure"]
    steps,counts=zip(*sorted((int(k),v) for k,v in data["takeover_successes"].items()))
    if any(not 0<=n<=total for n in counts):
        raise ValueError("Invalid rescue counts.")
    panel(fig,.667,.327,"D. TIMING EVIDENCE")
    fig.text(.681,.316,f"Hammer · {total} regressions",fontsize=8.1,va="center")
    ax=fig.add_axes((.717,.124,.256,.158),facecolor="none")
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set(color=RULE,linewidth=.65)
    ax.tick_params(length=1.9,width=.55,labelsize=7.0,pad=2)
    ax.set(xlim=(15,185),ylim=(-.9,29),xticks=steps,yticks=(0,10,20))
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e6d6b9",linewidth=.5)
    ax.plot(steps,counts,color=ACCENT,marker="o",markersize=3.2,linewidth=1.30)
    for step,count in zip(steps,counts):
        ax.annotate(str(count),(step,count),xytext=(0,3),textcoords="offset points",
                    ha="center",fontsize=7.6,color=ACCENT)
    fig.text(.686,.195,"Rescued",va="center",ha="center",fontsize=7.5,rotation=90)
    fig.text(.844,.046,"Reference takeover step",va="center",ha="center",fontsize=8.2)


def tradeoff(root):
    raw = json.loads((root/"analysis/cw3_late_projection_holdout.json").read_bytes())
    fig = plt.figure(figsize=(3.25,1.60),facecolor="white")
    box(fig,.010,.014,.98,.972)
    fig.text(.046,.872,"HELD-OUT CONTROL",fontweight="bold",fontsize=9.5,va="center")
    line(fig,(.046,.799),(.954,.799),ACCENT)
    ax = fig.add_axes((.269,.30,.674,.410),facecolor="none")
    ax.set(xlim=(-20,22),ylim=(-.58,1.58),xticks=(-20,-10,0,10,20),
           yticks=(1,0),yticklabels=("Hammer","Push Wall"))
    ax.tick_params(axis="x",length=2,width=.6,pad=2,labelsize=7.5)
    ax.tick_params(axis="y",length=0,pad=4,labelsize=8.2)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.spines["bottom"].set(color=RULE,linewidth=.62)
    ax.axvline(0,color=RULE,linewidth=.65)
    ax.axhline(.5,color="#ebddc4",linewidth=.55)
    for key, label, color, marker, offset in (
        ("continue","vs. ordinary update",TEAL,"o",.15),
        ("direction-shuffled","vs. shuffled directions",ACCENT,"D",-.15),
    ):
        for row, task in enumerate(("push-wall-v1","hammer-v1")):
            pair = raw["results"][task]["summary"]["200"]["paired"][f"directional_vs_{key}"]
            estimate = 100*pair["success_difference"]
            lo, hi = (100*bound for bound in pair["success_difference_95"])
            ax.errorbar(estimate,row+offset,xerr=[[estimate-lo],[hi-estimate]],fmt=marker,
                        color=color,markersize=3.3,capsize=2.1,elinewidth=1,
                        label=label if row == 0 else None)
    fig.text(.602,.156,"Success-rate difference (points)",fontsize=7.5,ha="center")
    fig.legend(*ax.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.503,.024),
               ncols=2,frameon=False,fontsize=7.1,handletextpad=.25,columnspacing=1.25)
    fig.savefig(root/"paper/figures/update_tradeoff.pdf",
                metadata={"Title":"Matched holdout success differences"})
    plt.close(fig)


def main():
    root=Path(__file__).resolve().parents[1]
    with plt.rc_context({
        "font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],
        "font.size":8.5,"mathtext.fontset":"stix","pdf.fonttype":42,"text.color":INK,
        "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"savefig.facecolor":"white",
    }):
        fig=plt.figure(figsize=(6.75,2.99),facecolor="white")
        benchmark(fig,root)
        takeover(fig,root)
        intervention(fig)
        results(fig,root)
        fig.savefig(root/"paper/figures/motivation.pdf",dpi=300,
                    metadata={"Title":"Recovery benchmark and bounded continual updates"})
        fig.savefig(root/"paper/figures/motivation.png",dpi=280)
        plt.close(fig)
        tradeoff(root)


if __name__=="__main__":
    main()
