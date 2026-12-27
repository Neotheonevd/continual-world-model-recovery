"""Execute one saved continual shared model on all five tasks with fresh physics starts."""
import argparse
import json
from pathlib import Path
import torch

from critical_continual import PhysicalTask, model_for, Scene, NAMES


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path,help="A completed R4 seed folder containing final_models.pt")
    ap.add_argument("--method",default="balanced_signed")
    ap.add_argument("--scene-seed",type=int,default=100013)
    ap.add_argument("--trials",type=int,default=32)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    if args.trials<1:ap.error("trials must be positive")
    torch.set_num_threads(1)
    record=json.loads((args.run/"metrics.json").read_text())
    if len(record["phases"])!=6:
        raise ValueError("Choose a complete six-stage run")
    family=record["family"]
    p=torch.load(args.run/"final_models.pt",map_location="cpu",weights_only=True)
    if args.method not in p:ap.error("method must be one of "+", ".join(p))
    net=model_for(family)
    tasks=[PhysicalTask(family,i)for i in range(5)]
    try:
        results={}
        for j,task in enumerate(tasks):
            scene=Scene(tasks,[j],args.trials,args.scene_seed+701*j)
            result=scene.rollout(net,p[args.method],examples=True)
            results[str(j)]=dict(success=result["success"].astype(int).tolist(),
                                 example=result["examples"][str(j)],cue=task.cue,goal=task.goal.tolist())
            label=NAMES[j]if family=="point"else f"Gravity/force {task.cue:+.2f}"
            print(f"Task {j+1} {label}: {int(result['success'].sum())}/{args.trials}",flush=True)
        if args.out:
            args.out.write_text(json.dumps(dict(family=family,training_seed=record["seed"],
                  scene_seed=args.scene_seed,method=args.method,tasks=results),indent=2),encoding="utf-8")
    finally:
        for task in tasks:task.close()


if __name__=="__main__":
    main()
