"""Rebuild the CartPole critical-update tables from the saved per-seed logs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root):
    folders = sorted((root/"C12-critical-update").glob("cartpole-*"))
    if not folders:
        raise FileNotFoundError("Missing C12-critical-update runs")
    rows, front = [], []
    for folder in folders:
        if read(folder/"metadata.json")["status"] != "ok":
            raise ValueError(f"Incomplete run {folder}")
        row = read(folder/"metrics.json")
        aux = read(root/"C12-critical-frontier"/folder.name/"metrics.json")
        if row["seed"] != aux["seed"] or abs(row["d_norm"]-aux["delta_norm"])>1e-7:
            raise ValueError("Different training branch in frontier run")
        for kind in ("fixed","cem"):
            assert not row[kind]["0.0"]["failed"]
            for v in row[kind].values():
                assert v["failed"] == v["single"]-v["repair"]+v["later_loss"]
        for m in row["methods"].values():
            assert m["failure"] == row["test"]["n"]-row["test"]["survived"]+m["lost"]-m["gained"]
        rows.append(row)
        front.append(aux)

    seeds = [r["seed"] for r in rows]
    if len(set(seeds)) != len(rows):
        raise ValueError("Duplicate training seed")
    boot = np.random.default_rng(1326).integers(len(rows),size=(20000,len(rows)))
    def ci(x):
        x = np.asarray(x)
        return [float(x.mean()), *np.percentile(x[boot].mean(1), [2.5,97.5]).tolist()]

    n = np.array([r["test"]["survived"] for r in rows])
    all_n = np.array([r["test"]["n"] for r in rows])
    out = dict(seeds=seeds,n=int(all_n.sum()),survived=int(n.sum()),
               missing=sum(r["test"]["missing"] for r in rows),ties=sum(r["test"]["ties"] for r in rows),
               n_train=sum(r["fit"]["survived"] for r in rows),
               solver_max_gap=max(r["solver"]["gap"] for r in rows),
               max_jvp_error=max(r["solver"]["slope_error"] for r in rows),
               max_sim_error=max(r["simulator_error"] for r in rows),
               gate=dict(Counter(r["gate"]["chosen"] for r in rows)),
               matched_scales=[r["matched_scale"] for r in rows])
    for kind in ("fixed","cem"):
        def coeff(e):
            return np.array([r[kind+"_coeff"][e]["C"] for r in rows])
        band = {e:dict(estimate=ci(coeff(e)),pooled_prediction_at_one=float(n@coeff(e)),
                       support_events=sum(r[kind+"_coeff"][e]["rows"] for r in rows))
                for e in rows[0][kind+"_coeff"]}
        levels = {}
        for a in rows[0][kind]:
            counts = {k:sum(r[kind][a][k] for r in rows) for k in rows[0][kind][a]}
            failed = np.array([r[kind][a]["failed"] for r in rows])
            pred = float(a)*coeff("0.003")
            lin = np.array([r[kind][a]["S"] for r in rows])
            counts.update(predicted=float(n@pred),observed_percent=ci(100*failed/n),
                          observed_minus_C_pp=ci(100*(failed/n-pred)),
                          observed_minus_S_pp=ci(100*(failed-lin)/n))
            levels[a] = counts
        out[kind]=dict(bands=band,levels=levels)
    def metric(name, key):
        return np.array([r["methods"][name][key] for r in rows])
    names = list(rows[0]["methods"])
    old = metric("hold","new_mse")
    full = metric("full","new_mse")
    out["methods"] = {}
    for name in names:
        lost, gained, miss, mse = [metric(name,k) for k in ("lost","gained","failure","new_mse")]
        out["methods"][name] = dict(lost=int(lost.sum()),gained=int(gained.sum()),failure=int(miss.sum()),
            risk_pct=ci(100*lost/n), failure_pct=ci(100*miss/all_n),mse=ci(mse),
            retained_pct=float(100*(old-mse).mean()/(old-full).mean()))
    out["paired"] = {}
    for name in ["scale_mse","scale_norm","full","viability"]:
        delta = lambda k: metric("critical",k)-metric(name,k)
        out["paired"][name]=dict(risk_pp=ci(100*delta("lost")/n),
            failure_pp=ci(100*delta("failure")/all_n),mse=ci(delta("new_mse")),
            less_loss=int((delta("lost")<0).sum()),more_loss=int((delta("lost")>0).sum()))
    out["by_seed"] = [dict(seed=r["seed"],n=r["test"]["survived"],selected=r["gate"]["chosen"],
                           losses={k:m["lost"] for k,m in r["methods"].items()}) for r in rows]
    f = {k:sum(r[k] for r in front) for k in ("frontier","old_viable","eligible","starts","enumerated")}
    f["levels"] = {}
    for a in front[0]["levels"]:
        data = [r["levels"][a] for r in front]
        agg = {k:sum(t[k] for t in data) for k in ("fixed","cem","missing_cem")}
        for method in ("two_fixed","two_cem","all_fixed","all_cem","fixed_cem","gap_fixed","gap_cem"):
            count = {k:sum(t[method][k] for t in data) for k in ("tp","fp","fn","tn")}
            assert sum(count.values())==f["eligible"]
            assert count["tp"]+count["fn"]==agg[method.split("_")[-1]]
            agg[method] = count
        for policy in ("fixed","cem"):
            agg["extra_hits_"+policy] = ci([t["two_"+policy]["tp"]-t["gap_"+policy]["tp"] for t in data])
        f["levels"][a]=agg
    f["by_seed"]=[dict(seed=r["seed"],eligible=r["eligible"],fixed=r["levels"]["1.0"]["fixed"],
                       cem=r["levels"]["1.0"]["cem"]) for r in front]
    out["physical"]=f
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    values = summarize(args.runs)
    if args.out:
        args.out.write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Training seeds",values["seeds"],"old successes",values["survived"])
    for key in ("fixed","cem"):
        print(key,"alpha / predicted / S / failed / first takeover mismatch")
        for a,t in values[key]["levels"].items():
            print(a,round(t["predicted"],2),t["S"],t["failed"],t["mismatch"])
    print("method / lost / gained / risk % / all failures % / MSE gain retained %")
    for key,t in values["methods"].items():
        print(key,t["lost"],t["gained"],round(t["risk_pct"][0],3),round(t["failure_pct"][0],3),
              round(t["retained_pct"],3))
    print("Critical minus comparator, mean and 95% paired seed bootstrap intervals")
    for key,t in values["paired"].items():
        print(key,"risk",np.round(t["risk_pp"],3),"overall",np.round(t["failure_pp"],3))
    print("Physical frontier at alpha=1",values["physical"]["levels"]["1.0"])
