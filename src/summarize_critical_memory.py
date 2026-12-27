"""Reproduce R5 comparisons. Each training seed contributes one paired observation."""
import argparse
import json
from pathlib import Path
import numpy as np

from summarize_critical_continual import ci


def summary(paths):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(paths)]
    if len(rows) != 6 or len({r["seed"] for r in rows}) != 6:
        raise ValueError("Expected six distinct training seeds")
    assert all(len(r["records"]) == 5 for r in rows)
    keys = ("raw", "random", "near", "harm", "critical")
    scores = {}
    out = {"seeds": [r["seed"] for r in rows], "methods": {}, "paired": {}}
    measures = ("risk", "new", "old_success", "gained")
    for name in keys:
        values = []
        for r in rows:
            records = [u["raw"] if name == "raw" else u["methods"][name] for u in r["records"]]
            assert all(t["n_old"] == r["old_success"] for t in records)
            values.append([np.mean([100*t["lost"]/t["n_old"] for t in records]),
                           np.mean([100*t["new_success"]/t["new_n"] for t in records]),
                           np.mean([100*t["old_success"]/t["n"] for t in records]),
                           np.mean([100*t["gained"]/t["n"] for t in records])])
        scores[name] = np.array(values)
        result = {k:ci(scores[name][:,j]) for j,k in enumerate(measures)}
        if name != "raw":
            result["selected_harm"] = sum(sum(r["memory"]["selected"][name]) for r in rows)
            result["capacity"] = sum(r["memory"]["actual_slots"][name] for r in rows)
            result["ranking"] = {}
            for k in ("2","8","32"):
                corr = [r["ranking"][name][k] for r in rows if r["ranking"][name][k] is not None]
                result["ranking"][k] = dict(mean=float(np.mean(corr)) if corr else None,
                                            defined=len(corr))
        out["methods"][name] = result
    for name in ("near","harm","critical"):
        for other in ("random","near","harm"):
            if name == other:continue
            diff=scores[name]-scores[other]
            out["paired"][name+"-"+other] = {
                k:ci(diff[:,i]) for i,k in enumerate(measures)}
    out["pool"] = sum(r["memory"]["n_pool"] for r in rows)
    out["label_steps"] = sum(r["memory"]["label_steps"] for r in rows)
    out["rollin_steps"] = sum(r["memory"]["rollin_steps"] for r in rows)
    out["estimated_bytes_per_slot"] = rows[0]["memory"]["slot_bytes"]
    out["proposal_count"] = sum(len(r["records"]) for r in rows)
    out["max_gap"] = max(v["gap"] for r in rows for u in r["records"] for v in u["methods"].values())
    out["seconds"] = sum(r["seconds"] for r in rows)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    data = {}
    data["point"] = summary((args.runs/"C12-R5-memory").glob("point-*/metrics.json"))
    cartpole = list((args.runs/"C12-R5-cartpole").glob("cartpole-*/metrics.json"))
    cartpole.extend((args.runs/"C12-R5-cartpole-retry").glob("cartpole-*/metrics.json"))
    data["cartpole"] = summary(cartpole)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for family,r in data.items():
        print(family, "pool", r["pool"],"label transitions",r["label_steps"],"max gap",r["max_gap"])
        for name,entry in r["methods"].items():
            print(name, np.round(entry["risk"],2), np.round(entry["new"],2), entry.get("ranking",{}).get("8"))
        for key in ("critical-random","critical-near","near-random"):
            print(key,{k:np.round(x,2) for k,x in r["paired"][key].items()})

if __name__=="__main__":
    main()
