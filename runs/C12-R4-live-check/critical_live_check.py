"""Re-evaluate frozen final checkpoints on new physics scenes, all methods paired."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from critical_continual import PhysicalTask, model_for, Scene
from cartpole_search_critical import SOURCE_NAMES,run_record
from critical_signed_continual import SEEDS


def trial(family,seed,source,n):
    tasks=[PhysicalTask(family,i)for i in range(5)]
    try:
        record=json.loads((source/"metrics.json").read_text())
        assert record["seed"]==seed and record["family"]==family and len(record["phases"])==6
        checkpoint=source/"final_models.pt"
        p=torch.load(checkpoint,map_location="cpu",weights_only=True)
        net=model_for(family)
        scene_seed=240000013*seed+(100003 if family=="point" else 0)+9901
        scene=Scene(tasks,range(5),n,scene_seed)
        result={}
        for method,params in p.items():
            outcome=scene.rollout(net,params,examples=True)
            result[method]={str(j):dict(success=outcome["success"][scene.task_ids==j].astype(int).tolist(),
                                       example=outcome["examples"][str(j)])for j in range(5)}
        return dict(seed=seed,family=family,scene_seed=scene_seed,checkpoint_sha256=
                    hashlib.sha256(checkpoint.read_bytes()).hexdigest(),methods=result)
    finally:
        for task in tasks:task.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family",choices=("point","cartpole"),required=True)
    ap.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    ap.add_argument("--source",type=Path,default=Path("runs/C12-R4-signed"))
    ap.add_argument("--runs",type=Path,default=Path("runs/C12-R4-live-check"))
    ap.add_argument("--test",type=int,default=96)
    args=ap.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        name=f"{args.family}-{seed}"
        r=run_record(args.runs/name,dict(family=args.family,seed=seed,test=args.test,
                    source=str(args.source/name),threads=1),
                    lambda:trial(args.family,seed,args.source/name,args.test),
                    sources=SOURCE_NAMES+("critical_continual.py","critical_signed_continual.py","critical_live_check.py"))
        print(name,{m:[sum(x["success"])for x in v.values()]for m,v in r["methods"].items()},
              round(r["seconds"],1),flush=True)


if __name__=="__main__":
    main()
