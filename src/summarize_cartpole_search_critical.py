"""Seed-paired summaries for C12-R2. No test-driven tuning."""
import argparse
import json
from pathlib import Path

import numpy as np

from run import write_json

PREDICTORS=("two_winners","fixed_all","search_linear")
STAGES=(0,1,2)
SEEDS=(491,499,503,509,521,523,541,547)


def load(root, names):
    rows=[]
    for name in names:
        folder=root/name
        status=json.loads((folder/"metadata.json").read_text())["status"]
        if status!="ok":
            raise ValueError(f"Incomplete run {folder}: {status}")
        rows.append(json.loads((folder/"metrics.json").read_text()))
    return rows


def ci(values):
    x=np.asarray(values,dtype=float)
    sample=np.random.default_rng(1326).integers(len(x),size=(20000,len(x)))
    return [float(x.mean()),*np.percentile(x[sample].mean(1),[2.5,97.5]).tolist()]


def perf(count):
    tp,fp,fn=(count[k] for k in ("tp","fp","fn"))
    return dict(precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn) if tp+fn else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)


def sum_counts(rows,key=None):
    if key is not None:
        rows=[r[key] for r in rows]
    total={k:sum(r[k] for r in rows)for k in ("tp","fp","fn","tn")}
    return dict(**total,**perf(total))


def search_summary(records):
    result={}
    for stage in (None,*STAGES):
        group=[r for r in records if stage is None or r["stage"]==stage]
        cs={seed:[c for r in group if r["seed"]==seed for c in r["regions"] if c["frontier"]>0]
            for seed in SEEDS}
        all_rows=[c for seed in SEEDS for c in cs[seed]]
        common=sum(c["common_old_viable"] for c in all_rows)
        out=dict(starts=sum(c["starts"]for r in group for c in r["regions"]),
                 frontier=sum(c["frontier"]for c in all_rows),common=common)
        for policy in ("cem","stratified"):
            viable=sum(c[policy]["old_viable"]for c in all_rows)
            cover=sum(c[policy]["covered"]for c in all_rows)
            levels={}
            for alpha in ("0.0","0.0625","0.25","1.0"):
                rows=[c[policy]["levels"][alpha]for c in all_rows]
                outrow={k:sum(r[k] for r in rows) for k in
                        ("actual","common_actual","uncovered_actual","uncovered_detected",
                        "elite_changed","elite_error","bank_changed","bank_error","action_error","certified")}
                for pred in PREDICTORS:
                    outrow[pred]=sum_counts(rows,pred)
                    assert outrow[pred]["tp"]+outrow[pred]["fn"]==outrow["actual"]
                    assert sum(outrow[pred][k] for k in ("tp","fp","fn","tn"))==viable
                # F1 seed macro-mean, with undefined/no-positive/no-warning F1 assigned zero.
                f1_by_seed={m:[sum_counts([c[policy]["levels"][alpha] for c in cs[seed]],m)["f1"]
                               for seed in SEEDS] for m in PREDICTORS}
                outrow["f1_seed"]={m:ci(x)for m,x in f1_by_seed.items()}
                outrow["f1_delta_search_fixed"]=ci(np.asarray(f1_by_seed["search_linear"])-
                                                   np.asarray(f1_by_seed["fixed_all"]))
                levels[alpha]=outrow
            out[policy]=dict(old_viable=viable,covered=cover,levels=levels)
        for alpha in out["cem"]["levels"]:
            diff=[]
            for seed in SEEDS:
                n=sum(c["common_old_viable"]for c in cs[seed])
                diff.append(100*sum(c["stratified"]["levels"][alpha]["common_actual"]-
                                    c["cem"]["levels"][alpha]["common_actual"]for c in cs[seed])/n)
            out["cem"]["levels"][alpha]["strat_minus_cem_common_risk_pp"]=ci(diff)
        result["all" if stage is None else str(stage)]=out
    return result


def stage_summary(records):
    result={}
    for stage in (None,1,2):
        group=[r for r in records if stage is None or r["stage"]==stage]
        groups={seed:[r for r in group if r["seed"]==seed] for seed in SEEDS}
        def method_stat(r,name):
            m=r["methods"][name]
            n=sum(t["n"] for t in m["old"])
            old=sum(t["old_success"]for t in m["old"])
            lost=sum(t["lost"]for t in m["old"])
            gained=sum(t["gained"]for t in m["old"])
            success=sum(t["success"]for t in m["old"])
            assert success==old-lost+gained
            return dict(n=n,old=old,lost=lost,gained=gained,success=success,
                        risk=100*lost/old,total_failure=100*(n-success)/n,
                        new_success=m["new"]["success"],new_n=m["new"]["n"],
                        new_pct=100*m["new"]["success"]/m["new"]["n"],mse=m["new_mse"],
                        val_mse=m["val_mse"],norm=m["norm"])
        names=list(group[0]["methods"])
        stats={name:{seed:[method_stat(r,name)for r in groups[seed]]for seed in SEEDS}
               for name in names}
        def vector(name,k):
            return np.asarray([np.mean([m[k] for m in stats[name][seed]])for seed in SEEDS])
        out=dict(cells=len(group), methods={},paired={},by_seed=[])
        mse_gain=vector("hold","mse")-vector("full","mse")
        for name in names:
            allr=[m for seed in SEEDS for m in stats[name][seed]]
            totals={k:sum(m[k]for m in allr)for k in ("n","old","lost","gained","success","new_n","new_success")}
            gain=(vector("hold","mse")-vector(name,"mse")).mean()/mse_gain.mean()*100 if mse_gain.mean()>0 else None
            out["methods"][name]=dict(**totals,**{k:ci(vector(name,k))for k in
                  ("risk","total_failure","new_pct","mse","val_mse","norm")},retained_mse_pct=gain)
        for comp in ("scale_mse","full","all_actions","viability"):
            out["paired"][comp]={k:ci(vector("critical",k)-vector(comp,k))for k in
                                  ("risk","total_failure","new_pct","mse")}
        for seed in SEEDS:
            out["by_seed"].append(dict(seed=seed,methods={m:{k:float(vector(m,k)[SEEDS.index(seed)])
                     for k in ("risk","new_pct","mse")}for m in names}))
        out["solver_max_gap"]=max(r["solver"]["gap"]for r in group)
        out["all_solver_max_gap"]=max(r["all_solver"]["gap"]for r in group)
        out["harmful_rows"]=sum(r["fit"]["harmful"]for r in group)
        out["label_selected"]=sum(r["solver"].get("selected",0)for r in group)
        out["all_selected"]=sum(r["all_solver"].get("selected",0)for r in group)
        out["all_harmful_selected"]=sum(r["all_solver"]["harmful_selected"]for r in group)
        out["seconds"]=sum(r["seconds"]for r in group)
        out["fit_seconds"]=sum(r["fit_seconds"]for r in group)
        out["mse_match_val_abs"]=float(np.abs(vector("critical","val_mse")-vector("scale_mse","val_mse")).mean())
        result["all" if stage is None else str(stage)]=out
    return result


def diag_summary(rows):
    names=list(rows[0]["methods"])
    result=dict(starts=sum(r["starts"]for r in rows),frontier=sum(r["frontier"]for r in rows),
                old_viable=sum(r["old_viable"]for r in rows),
                true_harm=sum(r["true_harm"]for r in rows),fixed_alert_budget=sum(r["fixed_alert_budget"]for r in rows),
                bank_linear_error=sum(r["bank_linear_error"]for r in rows),
                bank_mid_error=sum(r["bank_mid_error"]for r in rows),methods={})
    for m in names:
        data=[r["methods"][m]for r in rows]
        result["methods"][m]=dict(**sum_counts(data),matched_hits=sum(r["matched_hits"]for r in data),
                action_error=sum(r["action_error"]for r in data),
                seed_f1=ci([perf(r)["f1"]for r in data]),
                f1_minus_linear=ci([perf(r["methods"][m])["f1"]-perf(r["methods"]["linear_search"])["f1"]for r in rows]))
    return result


def match_summary(rows, previous):
    seeds=[r["seed"] for r in rows]
    def metric(r,name):
        m=r["methods"][name]
        n=sum(t["n"] for t in m["old"])
        n_old=sum(t["old_success"]for t in m["old"])
        lost=sum(t["lost"]for t in m["old"])
        success=sum(t["success"]for t in m["old"])
        assert success == n_old-lost+sum(t["gained"]for t in m["old"])
        return dict(n=n,n_old=n_old,lost=lost,risk=100*lost/n_old,
                    old_failure=100*(n-success)/n,new_pct=100*m["new"]["success"]/m["new"]["n"],
                    new_success=m["new"]["success"],new_n=m["new"]["n"],mse=m["new_mse"])
    names=list(rows[0]["methods"])
    raw={m:[metric(r,m)for r in rows]for m in names}
    def vals(m,k):
        return np.array([v[k] for v in raw[m]])
    out=dict(seeds=seeds,methods={},paired={},by_seed=[])
    for m in names:
        out["methods"][m]=dict(**{k:ci(vals(m,k))for k in ("risk","old_failure","new_pct","mse")},
                               **{k:int(vals(m,k).sum())for k in ("n","n_old","lost","new_success","new_n")})
    for m in ("scale_new","scale_mse","full"):
        out["paired"][m]={k:ci(vals("critical",k)-vals(m,k))for k in ("risk","old_failure","new_pct","mse")}
    for i,r in enumerate(rows):
        k=r["grid"].index(r["new_matched_scale"])
        assert k==int(np.argmin(np.abs(np.asarray(r["new_val_scores"])-r["new_val_target"])))
        prior=next(q for q in previous if q["seed"]==r["seed"] and q["stage"]==r["stage"])
        # Verify the correction was reconstructed using its original development cohort.
        assert abs(prior["methods"]["critical"]["norm"]-r["methods"]["critical"]["norm"])<1e-8
        assert abs(prior["methods"]["critical"]["new_mse"]-r["methods"]["critical"]["new_mse"])<1e-10
        out["by_seed"].append(dict(seed=r["seed"],scale=r["new_matched_scale"],val_target=r["new_val_target"],
            val_matched=r["new_val_scores"][k],val_n=r["new_val_n"],
            outcomes={m:{key:raw[m][i][key]for key in ("risk","new_pct","lost","new_success")}for m in names}))
    return out


def summarize(root):
    search=load(root/"C12-R2-search",[f"cartpole-{seed}-s{s}"for seed in SEEDS for s in STAGES])
    stages=load(root/"C12-R2-stages",[f"cartpole-{seed}-s{s}"for seed in SEEDS for s in (1,2)])
    diag=load(root/"C12-R2-diagnostic",[f"cartpole-{seed}-s0"for seed in SEEDS])
    match_names=[f"cartpole-{seed}-s2"for seed in SEEDS]
    match=load(root/"C12-R2-match-control",match_names) if all(
        (root/"C12-R2-match-control"/name/"metrics.json").exists() for name in match_names) else None
    result=dict(seeds=SEEDS,search=search_summary(search),stages=stage_summary(stages),
                diagnostic=diag_summary(diag),
                per_run_seconds=dict(search=sum(r["seconds"]for r in search),
                                     stages=sum(r["seconds"]for r in stages),diagnostic=sum(r["seconds"]for r in diag)))
    if match is not None:
        result["control_match"]=match_summary(match,stages)
        result["per_run_seconds"]["control_match"]=sum(r["seconds"]for r in match)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,default=Path("runs"))
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    result=summarize(args.runs)
    write_json(args.out,result)
    s=result["search"]["all"]
    for name in ("cem","stratified"):
        d=s[name]
        print(name,d["old_viable"],d["covered"])
        for a in ("0.0625","0.25","1.0"):
            r=d["levels"][a]
            print(a, r["actual"], [(m,round(r[m]["f1"],3))for m in PREDICTORS],
                  "macro F1 diff",np.round(r["f1_delta_search_fixed"],3))
    for stage,r in result["stages"].items():
        print("stage",stage)
        for name,m in r["methods"].items():
            print(name,m["lost"],round(m["risk"][0],2),round(m["new_pct"][0],2),round(m["retained_mse_pct"],2)
                  if m["retained_mse_pct"] is not None else None)
        print("paired",r["paired"])
    print("diagnostic",result["diagnostic"])


if __name__=="__main__":
    main()
