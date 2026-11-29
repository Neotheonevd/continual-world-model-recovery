"""Evaluate fixed validation reference controllers on the hashed v1 dataset."""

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
from tworoom_geometry_gate import GEOMETRIES, configure
from visual_actuator_context import ActionAdapter
from visual_benchmark_qualification import SOURCES
from visual_two_probe import plan


def begin(env,task,scenes,i):
    if task!="tworoom":
        bridge.initialize(env,scenes,i,task)
        return
    env.reset(seed=int(scenes["episode"][i]))
    configure(env,GEOMETRIES[scenes["layout"][i]])
    env._set_state(scenes["start"][i].copy())
    env._set_goal_state(scenes["goal"][i].copy())


@torch.no_grad()
def reference(base,scenes,args,deadline):
    envs = [sv.make_env(args.task) for _ in scenes["episode"]]
    random_success = []
    success = np.zeros(len(envs),dtype=bool)
    rng = np.random.default_rng(697033)
    try:
        for i,env in enumerate(envs):
            begin(env,args.task,scenes,i)
            random_success.append(bool(bridge.step(env,rng.uniform(-1,1,(deadline,2)))))
            begin(env,args.task,scenes,i)
        goals = torch.cat([sv.encode(base,scenes["frames"][i:i+16],args.device) for i in range(0,len(envs),16)])
        calibration = tuple(torch.as_tensor(scenes[k],device=args.device,dtype=goals.dtype) for k in ("norm_mean","norm_std"))
        model = ActionAdapter(base,torch.eye(2,device=args.device),calibration)
        for t in range(0,deadline,sv.BLOCK):
            ids = np.flatnonzero(~success)
            if not len(ids):
                break
            frames = [sv.shown_frame(envs[i]) for i in ids]
            current = torch.cat([sv.encode(base,frames[i:i+16],args.device) for i in range(0,len(ids),16)])
            horizon = min(sv.HORIZON,(deadline-t)//sv.BLOCK)
            action = plan([model],current,goals[ids],np.zeros(len(ids),dtype=int),args,33079,t,horizon)[:,0].cpu().numpy()
            for i,command in zip(ids,action,strict=True):
                success[i] = bridge.step(envs[i],command)
    finally:
        for env in envs:
            env.close()
    random_success = np.asarray(random_success,dtype=bool)
    geometry = scenes.get("layout",np.full(len(envs),"all"))
    groups = {}
    for layout in np.unique(geometry):
        take = geometry==layout
        n = int(take.sum())
        fitted,random = int(success[take].sum()),int(random_success[take].sum())
        groups[str(layout)] = {"scenes":n,"frozen":fitted,"random":random,
                               "qualifies":fitted/n>=.30 and (fitted-random)/n>=.15}
    return {"groups":groups,"episodes":scenes["episode"].tolist(),"frozen":success.tolist(),"random":random_success.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--task",choices=("tworoom","pusht","reacher"),required=True)
    p.add_argument("--data",type=Path,default=Path("bench/v1"))
    p.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--samples",type=int,default=160)
    p.add_argument("--rounds",type=int,default=16)
    p.add_argument("--parallel",type=int,default=8)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest = args.data/"MANIFEST.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    spec = data["tasks"][args.task]
    path = args.data/spec["splits"]["validation"]["file"]
    hash_file = hashlib.sha256(path.read_bytes()).hexdigest()
    if hash_file!=spec["splits"]["validation"]["sha256"]:
        raise RuntimeError("Frozen validation dataset hash mismatch")
    deadline = max(spec["deadlines"])
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    hashes = {}
    for name in ("benchmark_v1_nominal.py","tworoom_geometry_gate.py","tworoom_certificate.py","tworoom_recovery_suite.py",*SOURCES):
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/benchmark_v1_nominal.md").read_bytes())
    part = root/"33079"
    part.mkdir()
    write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k not in ("bundle","data")},"deadline":deadline,
                                  "validation_sha256":hash_file,"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()})
    meta = {"sources":hashes,"started":datetime.now(timezone.utc).isoformat(),"status":"running","command":sys.argv,
            "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
    write_json(part/"metadata.json",meta)
    start = time.perf_counter()
    try:
        base = sv.load_model(args.bundle,args.task,args.device)
        result = reference(base,bridge.load_windows(path),args,deadline)
        write_json(part/"metrics.json",{**result,"seconds":time.perf_counter()-start})
        meta["status"] = "ok"
        print(args.task,result["groups"],flush=True)
    except Exception as error:
        meta.update(status="error",error=repr(error))
        raise
    finally:
        meta["ended"] = datetime.now(timezone.utc).isoformat()
        write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
