"""Qualify disjoint PushT and Reacher source windows for recovery benchmarking."""

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import external_recovery_witnesses as shared
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from visual_actuator_context import ActionAdapter


PROFILES = {
    "nominal": (0.,1.,0),
    "rotation_30": (30.,1.,0),
    "rotation_90": (90.,1.,0),
    "gain_075": (0.,.75,0),
    "delay_2": (0.,1.,2),
}
SOURCES = ("visual_benchmark_qualification.py","external_recovery_witnesses.py","pusht_continual.py",
           "pusht_data_bridge.py","visual_two_probe.py","visual_actuator_context.py","standard_visual.py",
           "tworoom_recovery.py","visual_recovery_pipeline.py","unseen_actuator.py","pusht_witness.py",
           "protection.py","propagation.py","run.py")


def physical_witness(env, task, scene, i, controls, profile):
    angle,strength,lag = profile
    radians = np.deg2rad(angle)
    inverse = np.array([[np.cos(radians),-np.sin(radians)],[np.sin(radians),np.cos(radians)]])
    plant = strength*inverse.T
    corrected = (controls@inverse.T/strength).clip(-1.,1.)
    queue = deque(np.zeros((lag,2)))
    bridge.initialize(env,scene,i,task)
    observed = sv.observation(env,task)
    if bridge.reached(env,task,observed,scene["goal"][i]):
        return 0
    for stamp,command in enumerate(np.pad(corrected,((0,sv.BUDGET-len(controls)),(0,0))),1):
        queue.append(command)
        physical = np.clip(plant@queue.popleft(),-1.,1.)
        if bridge.step(env,[physical]):
            return stamp
    return None


def trial(base,scene,args,seed):
    env = sv.make_env(args.task)
    rng = np.random.default_rng(seed+701)
    witnesses = {profile:[] for profile in PROFILES}
    rng_outcomes = []
    try:
        for i,commands in enumerate(scene["commands"]):
            for name,profile in PROFILES.items():
                witnesses[name].append(physical_witness(env,args.task,scene,i,commands,profile))
            planned = rng.uniform(-1.,1.,(sv.BUDGET,2))
            rng_outcomes.append(physical_witness(env,args.task,scene,i,planned,PROFILES["nominal"]))
    finally:
        env.close()
    stats = tuple(torch.as_tensor(scene[x],device=args.device) for x in ("norm_mean","norm_std"))
    model = ActionAdapter(base,torch.eye(2,device=args.device),stats)
    goal = sv.encode(base,scene["frames"],args.device)
    frozen,_ = shared.execute(base,model,scene,args,seed+17,goal)
    return {"episodes":scene["episode"].tolist(),"start_steps":scene["step"].tolist(),"witness_steps":witnesses,
            "frozen_success":frozen,"random_success_steps":rng_outcomes,"profiles":PROFILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--task",choices=("pusht","reacher"),required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,required=True)
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--samples",type=int,default=160)
    parser.add_argument("--rounds",type=int,default=16)
    parser.add_argument("--parallel",type=int,default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in SOURCES:
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/visual_benchmark_qualification.md").read_bytes())
    base = sv.load_model(args.bundle,args.task,args.device)
    for seed in args.seeds:
        part = root/str(seed)
        part.mkdir()
        f = args.bundle/args.task/"qualification_eval"/f"{seed}.npz"
        config = {**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed,"deadline":sv.BUDGET,
                  "windows_sha256":hashlib.sha256(f.read_bytes()).hexdigest()}
        write_json(part/"config.json",config)
        meta = {"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
                "command":sys.argv,"torch":torch.__version__,
                "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        start = time.perf_counter()
        try:
            row = trial(base,bridge.load_windows(f),args,seed)
            write_json(part/"metrics.json",{**row,"seconds":time.perf_counter()-start})
            meta["status"] = "ok"
            print(seed,args.task,{n:sum(t is not None and t>0 for t in vals) for n,vals in row["witness_steps"].items()},
                  "frozen",sum(row["frozen_success"]),"random",sum(x is not None and x>0 for x in row["random_success_steps"]),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
