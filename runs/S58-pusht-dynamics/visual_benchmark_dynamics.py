"""Calibrate continuous visual shifts and audit delay-based closure certificates."""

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
from visual_benchmark_qualification import PROFILES, SOURCES, physical_witness


def reexecute(env,task,scene,i,issued,gain,delay):
    bridge.initialize(env,scene,i,task)
    queue = deque(np.zeros((delay,2)))
    result = []
    for t,u in enumerate(issued,1):
        queue.append(u)
        control = queue.popleft()
        done = bridge.step(env,[control],gain)
        observed = sv.observation(env,task)
        if task=="reacher":
            physical = np.r_[observed,env.env.physics.data.qvel]
        else:
            physical = np.r_[observed,tuple(env.block.velocity),env.block.angular_velocity]
        result.append(physical)
        if done:
            return t,np.array(result)
    return None,np.array(result)


def trial(base,scene,args,seed):
    parent = sv.make_env(args.task)
    stats = tuple(torch.as_tensor(scene[x],device=args.device) for x in ("norm_mean","norm_std"))
    adapter = ActionAdapter(base,torch.eye(2,device=args.device),stats)
    goals = sv.encode(base,scene["frames"],args.device)
    profiles = {k:PROFILES[k] for k in ("nominal","rotation_30","gain_075","delay_2")}
    profiles["delay_5"] = (0.,1.,5)
    rng = np.random.default_rng(seed+269)
    report = {}
    try:
        for name,(angle,strength,delay) in profiles.items():
            angle = np.deg2rad(angle)
            gain = strength*np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]],dtype=np.float32)
            actual,plans = shared.execute(base,adapter,scene,args,seed+17,goals,gain=gain,delay=delay)
            witnesses = [physical_witness(parent,args.task,scene,i,commands,profiles[name])
                         for i,commands in enumerate(scene["commands"])]
            cert = [None]*len(actual)
            challenge_count = 0
            for i,(plan,known,result) in enumerate(zip(plans,witnesses,actual,strict=True)):
                finish,path = reexecute(parent,args.task,scene,i,plan,gain,delay)
                if int(finish is not None)!=result:
                    raise RuntimeError("Dynamics benchmark failed to reproduce closed-loop success")
                if delay and known is not None and known>0 and not result:
                    cutoff = sv.BUDGET-delay
                    for _ in range(2):
                        changed = plan.copy()
                        changed[cutoff:] = rng.uniform(-1.,1.,(delay,2))
                        alternate,trajectory = reexecute(parent,args.task,scene,i,changed,gain,delay)
                        if alternate is not None or not np.array_equal(path,trajectory):
                            raise RuntimeError("A future issued action changed the queued physical suffix")
                        challenge_count += 1
                    cert[i] = cutoff
            report[name] = {"profile":profiles[name],"witness_steps":witnesses,"frozen_success":actual,
                            "closure_certificate":cert,"suffix_replay_checks":challenge_count}
            print(args.task,seed,name,"frozen",sum(actual),"verified start",sum(t is not None and t>0 for t in witnesses),
                  "cutoff certificates",sum(t is not None for t in cert),flush=True)
        return {"profiles":report,"episodes":scene["episode"].tolist()}
    finally:
        parent.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--task",choices=("pusht","reacher"),required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seed",type=int,default=4013)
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
    for name in ("visual_benchmark_dynamics.py",*SOURCES):
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/visual_benchmark_dynamics.md").read_bytes())
    path = args.bundle/args.task/"qualification_eval"/f"{args.seed}.npz"
    part = root/str(args.seed)
    part.mkdir()
    write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"deadline":sv.BUDGET,
                                  "windows_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    meta = {"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
            "command":sys.argv,"torch":torch.__version__,
            "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
    write_json(part/"metadata.json",meta)
    start = time.perf_counter()
    try:
        base = sv.load_model(args.bundle,args.task,args.device)
        row = trial(base,bridge.load_windows(path),args,args.seed)
        write_json(part/"metrics.json",{**row,"seconds":time.perf_counter()-start})
        meta["status"] = "ok"
    except Exception as error:
        meta.update(status="error",error=repr(error))
        raise
    finally:
        meta["ended"] = datetime.now(timezone.utc).isoformat()
        write_json(part/"metadata.json",meta)


if __name__ == "__main__":
    main()
