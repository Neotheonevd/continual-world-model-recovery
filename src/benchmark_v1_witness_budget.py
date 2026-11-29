"""Calibrate uniform finite continuation search against exact v1 labels."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from benchmark_v1_exact_baselines import stepping
from build_benchmark_v1 import state_plant, state_settings
from run import write_json


BUDGETS = (4, 16, 64)


def success_paths(task, env, states, deadline, actions):
    q = states[:,None]
    terminated = np.zeros(q.shape[:-1],dtype=bool)
    for _ in range(deadline):
        commands = np.tile(np.arange(actions),q.shape[1])
        q, done = stepping(task,env,np.repeat(q,actions,axis=1),commands)
        terminated = np.repeat(terminated,actions,axis=1)|done
    success = ~terminated if task=="cartpole" else terminated
    return success.reshape(len(states),actions,-1)


def counts(task, env, states, deadline, actions):
    return success_paths(task,env,states,deadline,actions).sum(-1)


def rates(probabilities):
    return {"viable_actions":len(probabilities),"median_suffix_success":float(np.median(probabilities)),
            "uniform_search_miss":{str(draws):float(np.mean((1-probabilities)**draws)) for draws in BUDGETS}}


def evaluate(task, record):
    horizons, settings = state_settings(task)
    gold = record["viable_first_action"]
    if list(settings)!=list(record["profiles"]) or list(horizons)!=record["deadlines"].tolist():
        raise ValueError("Mismatch with the frozen v1 profile or deadline order")
    actions = gold.shape[-1]
    result = {"scenes":len(record["start"]),"settings":{}}
    all_p = []
    for j,(profile,params) in enumerate(settings.items()):
        env = state_plant(task,params)
        by_deadline = {}
        try:
            for i,deadline in enumerate(horizons):
                values = counts(task,env,record["start"],deadline,actions)
                if not np.array_equal(values>0,gold[:,j,i]):
                    raise ValueError(f"Exact enumeration disagrees with stored labels for {task}/{profile}/{deadline}")
                p = values[values>0]/actions**(deadline-1)
                by_deadline[str(deadline)] = rates(p)
                all_p.append(p)
        finally:
            env.close()
        result["settings"][profile] = by_deadline
    return {**result,"all":rates(np.concatenate(all_p))}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--data",type=Path,default=Path("bench/v1"))
    args = parser.parse_args()
    root = Path("runs")/args.name
    output = root/"enumerated"
    output.mkdir(parents=True,exist_ok=False)
    source = Path(__file__)
    sources = {}
    for path in (source,*(source.with_name(n) for n in ("build_benchmark_v1.py","benchmark_v1_exact_baselines.py",
                 "acrobot_recovery.py","cartpole_set_distillation.py","audit_reachability.py","visual_data.py","run.py"))):
        (root/path.name).write_bytes(path.read_bytes())
        sources[path.name] = digest(path)
    (root/"plan.md").write_bytes(Path("configs/benchmark_v1_witness_budget.md").read_bytes())
    manifest = args.data/"MANIFEST.json"
    spec = json.loads(manifest.read_bytes())
    write_json(output/"config.json",{"manifest_sha256":digest(manifest),"split":"validation","draws":BUDGETS})
    meta = {"sources":sources,"started":datetime.now(timezone.utc).isoformat(),"status":"running",
            "command":sys.argv}
    start = time.perf_counter()
    try:
        result = {}
        for task in ("cartpole","acrobot"):
            entry = spec["tasks"][task]["splits"]["validation"]
            path = args.data/entry["file"]
            if digest(path)!=entry["sha256"]:
                raise ValueError(f"Frozen validation data changed for {task}")
            with np.load(path,allow_pickle=False) as record:
                result[task] = evaluate(task,record)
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
