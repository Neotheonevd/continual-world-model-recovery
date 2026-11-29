"""Choose the registered external comparison using validation records only."""

import argparse
import json
from pathlib import Path


TASKS = ("pusht","reacher")
SEEDS = (4603,4619,4637,4651,4663)


def development(root, version, task):
    folder = root/f"{version}-{task}-rotation_35"
    rows = []
    for path in sorted(folder.glob("*/metadata.json")):
        meta = json.loads(path.read_bytes())
        if meta["status"]!="ok":
            continue
        result = json.loads((path.parent/"metrics.json").read_bytes())
        methods = result["methods"]
        counts = {m:{d:sum(x>0 for x in methods[m][f"{d}_hit"]) for d in ("old","new")}
                  for m in ("mir","terminal","conditional")}
        rows.append({"seed":int(path.parent.name),"n":len(result["episodes"]),"counts":counts})
    if len(rows)!=2:
        return {"rows":rows,"passes":False}
    old = {m:[r["counts"]["conditional"]["old"]-r["counts"][m]["old"] for r in rows]
           for m in ("mir","terminal")}
    n = sum(r["n"] for r in rows)
    new = sum(r["counts"]["conditional"]["new"]-r["counts"]["mir"]["new"] for r in rows)/n
    passed = new>=-.05 and all(sum(xs)>0 and all(x>=0 for x in xs) for xs in old.values())
    return {"rows":rows,"passes":passed,"new_delta_vs_mir":new,"old_delta_per_seed":old}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--remaining-seconds",type=int,required=True)
    a = p.parse_args()
    results = {key:{task:development(a.runs,key,task) for task in TASKS} for key in ("E03","E05")}
    feasible = [key for key,studies in results.items() if all(run["passes"] for run in studies.values())]
    selected = max(feasible,key=lambda key:min(t["new_delta_vs_mir"] for t in results[key].values())) if feasible else "E05"
    expanded = bool(feasible) and a.remaining_seconds>=3450
    print(json.dumps({"selected":selected,"cleared_development_gate":bool(feasible),
                      "seeds":SEEDS if expanded else SEEDS[:2],"validation":results},indent=2))


if __name__ == "__main__":
    main()
