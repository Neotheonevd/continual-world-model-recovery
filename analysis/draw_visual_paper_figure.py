"""Render an English method overview and matched closed-loop demonstration."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "method_replay"
FONTS = Path("C:/Windows/Fonts")
W, H = 12.4, 6.23
INK, GRAY, LINE, PANEL, TEAL = "#201E1B", "#53514D", "#C6A578", "#FCF9F3", "#346D70"


def main():
    mpl.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0,W), ylim=(0,H), aspect="equal")
    ax.axis("off")
    run = json.loads((ASSETS / "record.json").read_text(encoding="utf-8"))
    outcomes = json.loads((HERE / "visual_followups.json").read_text(encoding="utf-8"))

    def text(x, y, s, size=11, *, center=False, bold=False, color=INK):
        ax.text(x,y,s,va="center",ha="center" if center else "left",color=color,zorder=8,
                fontproperties=FontProperties(fname=FONTS / ("timesbd.ttf" if bold else "times.ttf"), size=size))

    def rule(points, color=GRAY, lw=.82, ls="-"):
        x, y = zip(*points)
        ax.plot(x,y,color=color,lw=lw,ls=ls,zorder=4,solid_joinstyle="round")

    def arrow(a,b,color=GRAY,ls="-",scale=8):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=scale,lw=.87,
                                    color=color,linestyle=ls,shrinkA=0,shrinkB=0,zorder=6))

    def panel(x,y,w,h,title):
        c=.10
        edge=[(x+c,y),(x+w-c,y),(x+w,y+c),(x+w,y+h-c),(x+w-c,y+h),
              (x+c,y+h),(x,y+h-c),(x,y+c)]
        ax.add_patch(Polygon(edge,closed=True,fc=PANEL,ec=LINE,lw=.78,zorder=1))
        rule([(x,y+h-.33),(x+w,y+h-.33)],LINE,.65)
        text(x+w/2,y+h-.166,title,14,center=True,bold=True)

    def frame(name,x,y,w,h=None,*,physical=False):
        h=w if h is None else h
        folder=ASSETS if physical else ASSETS/"pose_views"
        image=Image.open(folder/f"{name}.png").convert("RGB")
        iw,ih=image.size
        bounds=(.28,.02,.99,.81) if physical else (.031,.28,.97,1.)
        image=image.crop(tuple(round(p*n) for p,n in zip(bounds,(iw,ih,iw,ih))))
        extent=(x,x+w,y,y+h)
        if not physical:
            used=w*image.height/image.width
            if used < h:
                inset=(h-used)/2
                extent=(x,x+w,y+inset,y+h-inset)
                ax.add_patch(Rectangle((x,y),w,h,facecolor="#FDFDFD",edgecolor="none",zorder=1.8))
        ax.imshow(np.asarray(image),extent=extent,interpolation="lanczos",zorder=2)
        ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor="#544D44",lw=.45,zorder=3))

    panel(.13,4.17,4.12,1.94,"(a)  Observe a response")
    panel(4.34,4.17,3.46,1.94,"(b)  Store dynamics adapters")
    panel(7.89,4.17,4.38,1.94,"(c)  Identify the active dynamics")
    frame("b601_pusht_6s",.28,4.62,1.55,.98,physical=True)
    text(1.055,4.444,"Physical PushT context",9.4,center=True)
    rule([(1.95,4.40),(1.95,5.64)],LINE,.7)
    frame("initial",2.09,4.68,.83)
    frame("after_probe",3.25,4.68,.83)
    arrow((2.93,5.083),(3.24,5.083),TEAL)
    text(3.08,5.24,r"$a_{0:5}$",10.1,center=True)
    text(2.505,4.525,r"$o_0$",10.3,center=True)
    text(3.665,4.525,r"$o_5$",10.3,center=True)
    text(3.09,4.341,"Five actions. Poses re-rendered.",9.5,center=True)

    text(4.52,5.573,r"$z_t=E(o_t)$",11.2)
    arrow((5.34,5.571),(5.69,5.571))
    ax.add_patch(Rectangle((5.72,5.42),1.83,.302,fc="#F0E9DD",ec=LINE,lw=.63,zorder=2))
    text(6.635,5.567,r"$\hat z_{t+5}=F(z_t,A_i a_{t:t+5})$",10.5,center=True)
    rule([(4.52,5.22),(7.56,5.22)],LINE,.64)
    colors=mpl.colors.LinearSegmentedColormap.from_list("adapter",["#B69A85","#EEECE6","#69828F"])
    for i, values in enumerate(run["adapters"]):
        x=4.60+.775*i
        for r in range(2):
            for c in range(2):
                tone=colors((np.clip(values[r][c],-1.4,1.4)+1.4)/2.8)
                ax.add_patch(Rectangle((x+.197*c,4.69+.197*(1-r)),.181,.181,fc=tone,ec="none",zorder=2))
        text(x+.184,4.543,rf"$A_{i}$",11.2,center=True)
    text(6.07,4.338,r"Keep $A_0=I$ and learned $2\times2$ adapters.",9.65,center=True)

    text(8.07,5.602,r"$e_i=\mathrm{MSE}(\hat z_{5,i},E(o_5))$",11.2)
    text(11.44,5.602,"Measured",9.3)
    for i,(y,n) in enumerate(zip((5.32,5.102,4.884,4.666),run["errors"])):
        text(8.12,y,rf"$A_{i}$",10.2)
        ax.add_patch(Rectangle((8.48,y-.044),n/max(run["errors"])*2.38,.088,
                               fc=TEAL if i==run["selected"] else "#AAA8A1",ec="none",zorder=3))
        text(11.08,y,f"{n:.3f}",9.3,bold=i==run["selected"])
    cut=(run["errors"][0]-run["cutoff"])/max(run["errors"])*2.38+8.48
    rule([(cut,4.57),(cut,5.43)],"#9E6948",.9,":")
    text(cut+.09,5.415,r"$e_0-\tau$",8.6)
    text(8.10,4.365,r"$e_0-\min_{i>0}e_i>\tau$",10.6)
    text(10.09,4.365,r"Select $A_3$ in this episode",10.2,bold=True)
    arrow((4.255,5.065),(4.327,5.065),scale=6)
    arrow((7.81,5.065),(7.879,5.065),scale=6)

    panel(.13,1.45,12.14,2.63,"(d)  Paired closed-loop execution")
    rule([(3.76,1.62),(3.76,3.55)],LINE,.66)
    trace=fig.add_axes([.57/W,1.92/H,2.91/W,1.45/H])
    trace.set_facecolor("#F6F4EF")
    trace.spines[["top","right"]].set_visible(False)
    trace.spines[["left","bottom"]].set_color("#B7AC9D")
    trace.tick_params(length=2,pad=1.2,labelcolor=GRAY,labelsize=7.2)
    trace.grid(color="#DFDBD2",lw=.5)
    primary=np.asarray(run["traces"]["selected"]["positions"])
    baseline=np.asarray(run["traces"]["original"]["positions"])
    trace.plot(primary[:5,0],primary[:5,1],c=INK,lw=1.45,zorder=4)
    trace.plot(primary[4:,0],primary[4:,1],c=TEAL,lw=1.55,zorder=3)
    trace.plot(baseline[4:,0],baseline[4:,1],c="#766F68",ls="--",lw=1.22,zorder=3)
    trace.scatter(*primary[4],c=INK,s=14,zorder=5)
    trace.scatter(*primary[-1],c=TEAL,s=21,zorder=5)
    trace.scatter(*baseline[-1],c="#766F68",s=21,marker="x",zorder=5)
    text(1.99,3.545,"Recorded joint trajectories",10.7,center=True,bold=True)
    text(1.99,1.704,"Shoulder angle (rad)",8.8,center=True)
    ax.text(.270,2.625,"Elbow angle (rad)",rotation=90,ha="center",va="center",
            fontproperties=FontProperties(fname=FONTS/"times.ttf",size=8.6))

    frame("after_probe",4.02,2.08,1.12,1.10)
    text(4.58,3.36,"Shared probe",10.6,center=True,bold=True)
    text(4.58,1.87,r"Recorded pose at $t=5$",9.6,center=True)
    for y,color,words,first,last,tfirst,tlast in (
        (2.77,TEAL,r"Selected $A_3$","moving","selected_50",13,28),
        (1.66,"#77706A",r"Fixed $A_0$","original_30","original_50",30,50)):
        top=y>2
        text(6.05,y+.84,words,10.35,bold=True)
        a,b=6.05,7.49
        frame(first,a,y,.81,.70)
        frame(last,b,y,.81,.70)
        mid=y+.34
        rule([(5.15,2.63),(5.44,2.63),(5.44,mid)],color,.78)
        arrow((5.45,mid),(a-.02,mid),color,"-" if top else "--")
        arrow((a+.83,mid),(b-.02,mid),color,"-" if top else "--")
        for x,n in ((a,tfirst),(b,tlast)):
            ax.add_patch(Rectangle((x+.04,y+.48),.27,.17,fc="#F9F5EE",ec="none",zorder=3))
            text(x+.175,y+.565,f"{n}",8.2,center=True)
        text(8.45,mid,"Goal reached" if top else "Timed out",10.2,bold=top)
    rule([(9.48,1.64),(9.48,3.56)],LINE,.67)
    frame("goal",9.68,2.08,1.10,1.10)
    text(10.23,3.361,"Goal pose",10.6,center=True,bold=True)
    text(11.01,3.046,r"$\min_a J(a)$",10.7)
    text(11.01,2.773,r"$J=\|\hat z_H-z_g\|^2$",9.9)
    text(11.01,2.47,"Plan, execute,",9.45)
    text(11.01,2.21,"observe, repeat.",9.45)
    text(10.23,1.87,r"$z_g=E(o_g)$",10.0,center=True)

    panel(.13,.15,6.35,1.21,"(e)  Fit and calibrate")
    panel(6.58,.15,5.69,1.21,"(f)  Reconsider after a second observation")
    rule([(3.43,.28),(3.43,.934)],LINE,.65)
    text(.31,.856,"Fit one adapter per learned dynamics",10.4,bold=True)
    text(.31,.608,r"$\mathcal{L}_i=\operatorname{avg}_t\,\mathrm{MSE}(\hat z_{t+5},E(o_{t+5}))$",10.45)
    text(.31,.353,r"Update $A_i$. Freeze $E,F$.",9.55)
    text(3.57,.856,"Calibrate on held-out old dynamics",10.4,bold=True)
    text(3.57,.608,r"$\tau=\max\{0,Q_{.95}(e_0-\min_{i>0}e_i)\}$",10.5)
    text(3.57,.353,r"Use $A_0$ when the threshold is unmet.",9.55)
    for x,word in ((6.76,"Task"),(8.10,"Old goals"),(9.89,"New goals")):
        text(x,.867,word,10,bold=True)
    for task,y in (("pusht",.616),("reacher",.373)):
        d=outcomes[f"S10-{task}-reconsider"]
        text(6.76,y,"PushT" if task=="pusht" else "Reacher",10.2)
        for x,cond in ((8.10,"old"),(9.89,"new")):
            a,b=(d[cond]["outcomes"][m] for m in ("single","reconsider"))
            count=f"{a['successes']}/{a['trials']}  →  {b['successes']}/{b['trials']}"
            text(x,y,count,10.2,bold=cond=="new")
    for x in (7.86,9.65):
        rule([(x,.273),(x,.925)],LINE,.55)

    out=HERE/"visual_method_paper"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"),dpi=250)
    plt.close(fig)


if __name__=="__main__":
    main()
