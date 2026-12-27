"""Publication-sized summary for the second CartPole experiment round."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def figure(data,path):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#26364a","text.color":"#26364a","axes.edgecolor":"#9caab6"})
    blue,orange,teal,grey,red="#2165a9","#c47137","#00816d","#8797a8","#b04a45"
    fig,ax=plt.subplots(2,2,figsize=(13,8))
    fig.subplots_adjust(left=.13,right=.975,top=.88,bottom=.12,hspace=.58,wspace=.40)
    main=data["search"]["all"]
    a=ax[0,0]
    xs=np.arange(3)
    scales=("0.0625","0.25","1.0")
    for mode,color in (("cem",blue),("stratified",teal)):
        r=main[mode]["levels"]
        a.plot(xs,[r[k]["fixed_all"]["f1"]for k in scales],"o--",color=color,lw=1.6,
               label=f"{mode.upper()}: frozen pool")
        a.plot(xs,[r[k]["search_linear"]["f1"]for k in scales],"s-",color=color,lw=2,
               label=f"{mode.upper()}: linearized search")
    a.set(title="A  Physical-risk prediction across all 3 stages",xticks=xs,
          xticklabels=["1/16","1/4","1"],ylabel="Pooled F1",xlabel="Update fraction",ylim=(0,1.04))
    a.grid(axis="y",alpha=.2)
    a.legend(frameon=False,fontsize=8.3,loc="lower left")
    a=ax[0,1]
    diag=data["diagnostic"]["methods"]
    names=("fixed","linear_search","midpoint","exact_first","exact_last")
    labels=("Frozen pool","Linearized search","Midpoint search","Exact early round","Exact final round")
    i=np.arange(len(names))
    tp=np.array([diag[m]["tp"]for m in names])
    fn=np.array([diag[m]["fn"]for m in names])
    fp=np.array([diag[m]["fp"]for m in names])
    a.barh(i,tp,color=teal,label="True positives")
    a.barh(i,fn,left=tp,color=grey,label="False negatives")
    a.barh(i,fp,left=tp+fn,color=orange,label="False positives")
    a.set(yticks=i,yticklabels=labels,xlabel="Counts",title="B  Full-step score and search ablation")
    a.invert_yaxis()
    a.legend(frameon=False,ncol=3,fontsize=8,loc="lower center",bbox_to_anchor=(.5,-.36))
    a.grid(axis="x",alpha=.2)
    a=ax[1,0]
    m=data["stages"]["all"]["methods"]
    specs=[("hold","Hold",grey,(-2,-17)),("all_actions","All actions",grey,(4,-15)),
           ("viability","Viability",blue,(7,7)),("critical","Critical",teal,(6,5)),
           ("scale_mse","MSE shrink",orange,(-58,7)),("full","Full SGD",red,(4,5))]
    # Horizontal axis is old-success conditional failure; vertical new success.
    for key,name,color,offset in specs:
        x=m[key]["risk"][0]
        y=m[key]["new_pct"][0]
        a.scatter(x,y,s=62,color=color,zorder=3)
        a.annotate(name,(x,y),xytext=offset,textcoords="offset points",fontsize=9)
    a.set(xlabel="Old-skill loss (%)",ylabel="New-domain success (%)",
          title="C  Later-stage preservation / adaptation",xlim=(-.5,7.2),ylim=(76.5,88.3))
    a.grid(alpha=.2)
    a=ax[1,1]
    if "control_match" in data:
        r=data["control_match"]["paired"]
        y=np.arange(4)
        values=[r["scale_mse"]["risk"],r["scale_mse"]["new_pct"],
                r["scale_new"]["risk"],r["scale_new"]["new_pct"]]
        for j,v in enumerate(values):
            color=teal if j%2==0 else blue
            a.errorbar(v[0],j,xerr=[[v[0]-v[1]],[v[2]-v[0]]],fmt="o",color=color,
                       capsize=3,lw=1.8)
        a.axvline(0,ls="--",c=grey,lw=1)
        a.set(yticks=y,yticklabels=["MSE: old loss","MSE: new success",
                "Control: old loss","Control: new success"],
              xlabel="Critical minus matched shrink (percentage points)",
              title="D  Actual new-control matching, final stage")
        a.invert_yaxis()
        a.grid(axis="x",alpha=.2)
    else:
        a.set_axis_off()
    fig.suptitle("CartPole | Adaptive-search boundaries and real adaptation",
                 x=.06,ha="left",fontsize=17,fontweight="bold")
    fig.text(.06,.025,"A: 8 seeds × 3 frozen update forks; enriched 12-step physical frontier. "
             "B: 8 seeds, distinct states, stage 0, 145 actual harmful flips.\n"
             "C: 16 later-stage forks. D: 8 final-stage forks, independent new-domain validation and test; "
             "95% seed-paired bootstrap intervals.",fontsize=9)
    fig.savefig(path,dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("summary",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    figure(json.loads(args.summary.read_text()),args.output)
