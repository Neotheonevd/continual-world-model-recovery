"""Exact calibration of common-random-number pairs in finite native dynamics."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

from benchmark_v1_witness_budget import digest, success_paths
from build_benchmark_v1 import state_plant, state_settings
from run import write_json


def dynamics_rows(valid):
    probability_now_given_suffix = valid.mean(axis=1)
    early = probability_now_given_suffix.mean(axis=1,keepdims=True)
    late = valid.mean(axis=2)
    both = (valid*probability_now_given_suffix[:,None]).mean(axis=2)
    mean = early-late
    discordant = early+late-2*both
    paired_variance = discordant-mean**2
    independent_variance = early*(1-early)+late*(1-late)
    covariance = both-early*late
    if not np.allclose(independent_variance-paired_variance,2*covariance):
        raise ValueError("Exact paired variance identity disagrees with joint outcomes")
    pre_feasible = (early[:,0]>0)
    branch_chance = np.maximum(0,early-both)
    feasible_after = late>0
    return np.stack((paired_variance,independent_variance,covariance,mean,branch_chance,feasible_after),axis=-1)[pre_feasible]


def aggregate(rows):
    flat = rows.reshape(-1,6)
    if not len(flat):
        return {"states":0,"incumbents":0}
    paired,independent,covariance,gain,flag,feasible = flat.T
    total_flag = flag.sum()
    return {"states":len(rows),"incumbents":len(flat),"exact_closed":int(np.count_nonzero(feasible==0)),
            "positive_mean_correction":int(np.count_nonzero(gain>1e-12)),
            "mean_paired_variance":float(paired.mean()),"mean_independent_variance":float(independent.mean()),
            "variance_reduced":int(np.count_nonzero(covariance>1e-12)),
            "variance_increased":int(np.count_nonzero(covariance<-1e-12)),
            "single_early_success_late_failure_still_feasible":float((flag*feasible).sum()/total_flag) if total_flag else None}


def evaluate(task, record):
    deadlines, profiles = state_settings(task)
    labels = record["viable_first_action"]
    result = {"settings":{}}
    all_rows = []
    for j,(profile,params) in enumerate(profiles.items()):
        env = state_plant(task,params)
        result["settings"][profile] = {}
        try:
            for i,deadline in enumerate(deadlines):
                complete = success_paths(task,env,record["start"],deadline,labels.shape[-1])
                if not np.array_equal(complete.any(-1),labels[:,j,i]):
                    raise ValueError(f"Exact first-action labels changed for {task}/{profile}/{deadline}")
                rows = dynamics_rows(complete)
                all_rows.append(rows)
                result["settings"][profile][str(deadline)] = aggregate(rows)
        finally:
            env.close()
    return {**result,"all":aggregate(np.concatenate(all_rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--data",type=Path,default=Path("bench/v1"))
    args = parser.parse_args()
    run = Path("runs")/args.name
    output = run/"enumerated"
    output.mkdir(parents=True,exist_ok=False)
    source = Path(__file__)
    code = (source.name,"benchmark_v1_witness_budget.py","build_benchmark_v1.py","benchmark_v1_exact_baselines.py",
            "acrobot_recovery.py","cartpole_set_distillation.py","audit_reachability.py","visual_data.py","run.py")
    sources = {}
    for name in code:
        path = source.with_name(name)
        (run/name).write_bytes(path.read_bytes())
        sources[name] = digest(path)
    (run/"plan.md").write_bytes(Path("configs/benchmark_v1_pair_variance.md").read_bytes())
    manifest = args.data/"MANIFEST.json"
    spec = json.loads(manifest.read_bytes())["tasks"]
    write_json(output/"config.json",{"manifest_sha256":digest(manifest),"split":"validation"})
    meta = {"sources":sources,"started":datetime.now(timezone.utc).isoformat(),"status":"running","command":sys.argv}
    write_json(output/"metadata.json",meta)
    start = time.perf_counter()
    try:
        result = {}
        for task in ("cartpole","acrobot"):
            entry = spec[task]["splits"]["validation"]
            path = args.data/entry["file"]
            if digest(path)!=entry["sha256"]:
                raise ValueError(f"Frozen validation data changed for {task}")
            with np.load(path,allow_pickle=False) as data:
                result[task] = evaluate(task,data)
            print(task,result[task]["all"],flush=True)
        write_json(output/"metrics.json",{**result,"seconds":time.perf_counter()-start})
        meta["status"] = "ok"
    except Exception as error:
        meta.update(status="error",error=repr(error))
        raise
    finally:
        meta["ended"] = datetime.now(timezone.utc).isoformat()
        write_json(output/"metadata.json",meta)


if __name__ == "__main__":
    main()
