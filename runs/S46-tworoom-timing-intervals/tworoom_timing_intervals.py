"""Audit upper and lower closure rates using actual published-trace continuations."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_recovery import ROTATION, SEEDS, path_to_goal


def audit(scene,rollout,gain,deadline):
    steps=range(0,deadline+1,sv.BLOCK)
    positive=np.zeros((len(scene["episode"]),len(steps)),dtype=bool)
    negative=np.zeros_like(positive)
    env=sv.make_env("tworoom")
    count=0
    physical=np.eye(2,dtype=np.float32) if gain is None else gain
    try:
        for i,rows in enumerate(rollout["traces"]):
            bridge.initialize(env,scene,i,"tworoom")
            actual=rollout["success_steps"][i]
            stamp=rollout["first_impossible"][i]
            if actual is not None and stamp is not None:
                raise RuntimeError("The original rollout claims both physical success and impossibility")
            by_step={int(t):np.array((x,y),dtype=np.float32) for t,_,x,y in rows}
            for j,t in enumerate(steps):
                if t==0 or actual is not None:
                    positive[i,j]=True
                elif t==deadline or (stamp is not None and stamp<=t):
                    negative[i,j]=True
                else:
                    env._set_state(by_step[t])
                    route=path_to_goal(env,physical)
                    count+=1
                    positive[i,j]=route is not None and len(route)<=deadline-t
            positive[i]=np.maximum.accumulate(positive[i,::-1])[::-1]
            negative[i]=np.maximum.accumulate(negative[i])
    finally:
        env.close()
    if (positive & negative).any():
        raise RuntimeError("An actual or reference witness contradicts a closed-window certificate")
    return {"steps":list(steps),"verified_still_open":positive.astype(int).tolist(),
            "verified_closed":negative.astype(int).tolist(),"reference_continuations_attempted":count}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S46-tworoom-timing-intervals")
    parser.add_argument("--input-run",default="S40-tworoom-official")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    source=Path("runs")/args.input_run
    files=("tworoom_timing_intervals.py","tworoom_recovery.py","pusht_data_bridge.py","pusht_continual.py",
           "standard_visual.py","visual_actuator_context.py","visual_recovery_pipeline.py","pusht_witness.py",
           "protection.py","propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/tworoom_timing_intervals.md").read_bytes())
    for seed in args.seeds:
        p=source/str(seed)
        f=args.bundle/"tworoom"/"official_windows"/f"{seed}.npz"
        with np.load(f,allow_pickle=False) as stored:
            scene=dict(stored)
        configuration=json.loads((p/"config.json").read_text())
        assert hashlib.sha256(f.read_bytes()).hexdigest()==configuration["windows_sha256"]
        deadline=configuration["budget"]
        raw=(p/"metrics.json").read_bytes()
        metrics=json.loads(raw)
        assert metrics["episodes"]==scene["episode"].tolist()
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{"seed":seed,"input_run":args.input_run,"deadline":deadline,
                                       "input_sha256":hashlib.sha256(raw).hexdigest(),
                                       "windows_sha256":configuration["windows_sha256"]})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"hardware":"CPU"}
        write_json(part/"metadata.json",meta)
        began=time.perf_counter()
        try:
            methods={method:{d:audit(scene,o[d],gain,deadline) for d,gain in (("old",None),("new",ROTATION))}
                     for method,o in metrics["methods"].items()}
            elapsed=time.perf_counter()-began
            write_json(part/"metrics.json",{"methods":methods,"seconds":elapsed,"episodes":metrics["episodes"]})
            meta["status"]="ok"
            print(seed,{m:d["old"]["reference_continuations_attempted"] for m,d in methods.items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
