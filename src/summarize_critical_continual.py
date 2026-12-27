"""Summarize independent replication, cumulative trajectories and the Point audit."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(root):
    rows=[]
    for p in sorted(root.glob("*/metrics.json")):
        if load(p.parent/"metadata.json")["status"]=="ok":
            rows.append(load(p))
    return rows


def ci(values):
    v=np.asarray(values,dtype=float)
    boot=np.random.default_rng(1326).integers(len(v),size=(20000,len(v)))
    return [float(v.mean()),*np.percentile(v[boot].mean(1),[2.5,97.5]).tolist()]


def independent(rows):
    names=list(rows[0]["methods"])
    vals={m:{}for m in names}
    for m in names:
        for metric in ("risk","new_pct","old_failure"):
            v=[]
            for r in rows:
                data=r["methods"][m]
                n=sum(t["n"]for t in data["old"])
                old=sum(t["old_success"]for t in data["old"])
                lost=sum(t["lost"]for t in data["old"])
                failure=n-sum(t["success"]for t in data["old"])
                v.append(dict(risk=lost/old*100,new_pct=data["new"]["success"]/data["new"]["n"]*100,
                              old_failure=failure/n*100)[metric])
            vals[m][metric]=np.asarray(v)
    out=dict(seeds=[r["seed"]for r in rows],
             methods={m:{k:ci(v)for k,v in data.items()}for m,data in vals.items()},
             paired={m:{k:ci(vals["critical"][k]-vals[m][k])for k in vals[m]}for m in names if m!="critical"})
    out["by_seed"]=[dict(seed=r["seed"],methods={m:{k:float(v[i])for k,v in vals[m].items()}for m in names})
                    for i,r in enumerate(rows)]
    out["val_match_abs_max"]=max(abs(r["new_val_target"]-r["new_val_scores"][r["grid"].index(r["new_matched_scale"])])
                                 for r in rows)
    return out


def cumulative(rows):
    methods=list(rows[0]["phases"][0]["methods"])
    out=dict(seeds=[r["seed"]for r in rows],family=rows[0]["family"],methods={},paired={},by_seed=[])
    vectors={}
    for m in methods:
        stats=[]
        for row in rows:
            phases=row["phases"]
            assert len(phases)==6 and len(phases[-1]["seen"])==5
            rate=np.asarray([[np.mean(p["methods"][m]["tasks"][str(j)]["success"])if j in p["seen"]else np.nan
                              for j in range(5)]for p in phases])
            acquired=np.asarray([rate[j,j]for j in range(5)])
            final=rate[-1]
            lost=total=0
            for j in range(5):
                acquired_bits=np.asarray(phases[j]["methods"][m]["tasks"][str(j)]["success"],bool)
                final_bits=np.asarray(phases[-1]["methods"][m]["tasks"][str(j)]["success"],bool)
                total+=acquired_bits.sum()
                lost+=(acquired_bits&~final_bits).sum()
            updates=[u for p in phases for u in p["methods"][m]["updates"]]
            decisions=Counter(u.get("gate",{}).get("chosen","raw")for u in updates)
            solvers=[u["solver"]for u in updates if "solver" in u]
            stats.append(dict(final=100*final.mean(),acquisition=100*acquired.mean(),
                         mastered=int((final>=.8).sum()),forgetting=100*np.mean(np.nanmax(rate,axis=0)-final),
                         anchored_risk=100*lost/max(1,total),anchored_n=int(total),anchored_lost=int(lost),
                         final_per_task=final.tolist(),acq_per_task=acquired.tolist(),
                         matrix=[[None if np.isnan(x)else float(x)for x in p]for p in rate],
                         choices=dict(decisions),proposal_losses=sum(s.get("proposal_losses",0)for s in solvers),
                         positive_pivots=sum(s.get("positive_pivots",0)for s in solvers),
                         new_selected=sum(s.get("new_selected",0)for s in solvers),
                         old_selected=sum(s.get("old_selected",0)for s in solvers),
                         solver_rejected=sum(bool(s.get("rejected",False)or s.get("error"))for s in solvers)))
        keys=("final","acquisition","mastered","forgetting","anchored_risk")
        vectors[m]={key:np.array([s[key]for s in stats])for key in keys}
        choice=Counter()
        for s in stats:choice.update(s["choices"])
        out["methods"][m]=dict(**{key:ci(vectors[m][key])for key in keys},
              final_per_task=(100*np.mean([s["final_per_task"]for s in stats],axis=0)).tolist(),
              acq_per_task=(100*np.mean([s["acq_per_task"]for s in stats],axis=0)).tolist(),
              choices=dict(choice),all_five_mastered=sum(s["mastered"]==5 for s in stats),
              anchored_n=sum(s["anchored_n"]for s in stats),anchored_lost=sum(s["anchored_lost"]for s in stats),
              proposal_losses=sum(s["proposal_losses"]for s in stats),positive_pivots=sum(s["positive_pivots"]for s in stats),
              new_selected=sum(s["new_selected"]for s in stats),old_selected=sum(s["old_selected"]for s in stats),
              solver_rejected=sum(s["solver_rejected"]for s in stats))
        if not out["by_seed"]:
            out["by_seed"]=[dict(seed=row["seed"],methods={})for row in rows]
        for i,s in enumerate(stats):out["by_seed"][i]["methods"][m]=s
    for m in methods:
        if m=="replay":continue
        for b in ("replay","shrink","critical","balanced_shrink","balanced_old"):
            if b not in methods or m==b:continue
            out["paired"][m+"-minus-"+b]={k:ci(vectors[m][k]-vectors[b][k])for k in vectors[m]}
    return out


def theory(rows):
    n=sum(r["test"]["old_success"]for r in rows)
    out=dict(seeds=[r["seed"]for r in rows],n=sum(r["test"]["n"]for r in rows),old_success=n,
             bands={},levels={})
    for e in rows[0]["coefficient"]["bands"]:
        out["bands"][e]=dict(support=sum(r["coefficient"]["bands"][e]["harm"]for r in rows),
             prediction_full=sum(r["coefficient"]["bands"][e]["coefficient"]*r["test"]["old_success"]for r in rows))
    for a in rows[0]["test"]["levels"]:
        values=[r["test"]["levels"][a]for r in rows]
        out["levels"][a]={k:sum(x[k]for x in values)for k in values[0]if k!="labelled"}
        out["levels"][a]["predicted_at_0.01"]=float(a)*out["bands"]["0.01"]["prediction_full"]
        out["levels"][a]["closed_loop_rate"]=ci([100*r["test"]["levels"][a]["failed"]/r["test"]["old_success"]for r in rows])
        assert out["levels"][a]["failed"]==out["levels"][a]["single"]-out["levels"][a]["repairs"]+out["levels"][a]["later"]
    return out

def live_summary(rows):
    names=list(rows[0]["methods"])
    values={m:np.array([[np.mean(t["success"])for t in r["methods"][m].values()]for r in rows])
            for m in names}
    return dict(seeds=[r["seed"]for r in rows],methods={
        m:dict(final=ci(100*a.mean(1)),final_per_task=(100*a.mean(0)).tolist(),
               mastered=ci((a>=.8).sum(1)),all_five_mastered=int((a>=.8).all(1).sum()),
               mastered_by_seed=(a>=.8).sum(1).tolist(),
               by_seed=(100*a).tolist())for m,a in values.items()},
        paired={m:ci(100*(values["balanced_signed"]-a).mean(1))for m,a in values.items()
                if m!="balanced_signed"})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,default=Path("runs"))
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    i=records(args.runs/"C12-R3-independent")
    r3=records(args.runs/"C12-R3-continual")
    pt=records(args.runs/"C12-R3-point-theory")
    out=dict(independent=independent(i),point_theory=theory(pt),r3={},r4={},live={})
    for name in ("r3","r4"):
        val=r3 if name=="r3"else records(args.runs/"C12-R4-signed")
        for family in ("point","cartpole"):
            rows=[r for r in val if r["family"]==family and len(r["phases"])==6]
            if rows:out[name][family]=cumulative(rows)
    fresh=records(args.runs/"C12-R4-live-check")
    for family in ("point","cartpole"):
        rows=[r for r in fresh if r["family"]==family]
        if rows:out["live"][family]=live_summary(rows)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("independent",out["independent"]["paired"]["scale_new"])
    print("point theory",out["point_theory"]["levels"])
    for name in ("r3","r4"):
        for family,r in out[name].items():
            print(name,family,len(r["seeds"]))
            for method,m in r["methods"].items():
                print(method,"final",np.round(m["final"],2),"acq",np.round(m["acquisition"],2),
                      "mastered",round(m["mastered"][0],2),"all five",m["all_five_mastered"],"hold",m["choices"].get("hold",0))
            for compare in ("repair-minus-shrink","balanced_signed-minus-balanced_shrink"):
                if compare in r["paired"]:print(compare,r["paired"][compare])


if __name__=="__main__":
    main()
