"""Qualify independent doorway topologies for a continuous visual recovery suite."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import standard_visual as sv
from run import write_json
from tworoom_certificate import evaluate
from tworoom_recovery import ALL_SEEDS, SEEDS, path_to_goal, training_set
from tworoom_recovery_suite import transform
from visual_actuator_context import ActionAdapter


GEOMETRIES={
    "base":(1,10,(49,),(14,)),
    "narrow_high":(1,10,(165,),(10,)),
    "horizontal":(0,10,(87,),(13,)),
    "two_thick_doors":(1,22,(54,158),(12,16)),
}


def configure(env,shape):
    axis,thickness,locations,sizes=shape
    wall,door=env.variation_space["wall"],env.variation_space["door"]
    wall["axis"].set_value(axis)
    wall["thickness"].set_value(thickness)
    door["number"].set_value(len(locations))
    locations=list(locations)+[49]*(3-len(locations))
    sizes=list(sizes)+[14]*(3-len(sizes))
    door["position"].set_value(np.asarray(locations,dtype=np.int64))
    door["size"].set_value(np.asarray(sizes,dtype=np.int64))
    env._cache_params()


def scene_set(seed,shape,args):
    rng=np.random.default_rng(seed)
    axis,_,doors,_=shape
    normal=0 if axis==1 else 1
    env=sv.make_env("tworoom")
    samples={key:[] for key in ("episode","start","goal","frames")}
    paths=[]
    try:
        for k in range(256):
            stamp=seed*314159+k
            direction=rng.choice((-1.,1.))
            tangent=rng.choice(doors)
            start,goal=np.empty(2,dtype=np.float32),np.empty(2,dtype=np.float32)
            start[normal]=112-direction*rng.uniform(29,43)
            goal[normal]=112+direction*rng.uniform(28,42)
            start[1-normal],goal[1-normal]=tangent+rng.uniform(-15,15,2)
            options={"state":start,"target_state":goal}
            lengths=[]
            for gain in (np.eye(2,dtype=np.float32),transform(60)):
                env.reset(seed=stamp,options=options)
                configure(env,shape)
                env._set_state(start.copy())
                env._set_goal_state(goal.copy())
                goal_image=env._target_img.permute(1,2,0).numpy().copy()
                real=path_to_goal(env,gain)
                lengths.append(None if real is None else len(real))
            if any(t is None or t>args.budget for t in lengths):
                continue
            for key,val in zip(samples,(stamp,start,goal,goal_image),strict=True):
                samples[key].append(val)
            paths.append(lengths)
            if len(paths)==args.trials:
                return {key:np.asarray(val) for key,val in samples.items()},paths
    finally:
        env.close()
    raise RuntimeError(f"Only {len(paths)} valid physical continuations under {shape}")


def trial(base,args,seed):
    data=training_set(seed)
    raw=torch.as_tensor(data["train_commands"],device=args.device)
    stats=raw.mean((0,1)),raw.std((0,1))
    outputs={}
    for i,(name,shape) in enumerate(GEOMETRIES.items()):
        scene,paths=scene_set(seed+131*i,shape,args)
        def geometry(env):
            configure(env,shape)
        normal=ActionAdapter(base,torch.eye(2,device=args.device),stats)
        identified=ActionAdapter(base,torch.as_tensor(transform(60),device=args.device),stats)
        diag={}
        for method,model,gain in (("nominal",normal,None),("shifted_frozen",normal,transform(60)),
                                  ("shifted_oracle",identified,transform(60))):
            r=evaluate(base,[model],scene,args,seed+17,args.budget,gain=gain,physics=geometry,directed=True)
            if r["projection_errors"]:
                raise RuntimeError("The modified native geometry does not obey the bound")
            diag[method]=r
        outputs[name]={"layout":shape,"methods":diag,"witness_steps":paths,
                       "start":scene["start"].tolist(),"goal":scene["goal"].tolist()}
    return {"geometries":outputs}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S51-tworoom-geometry")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,choices=ALL_SEEDS,default=SEEDS[:2])
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--budget",type=int,choices=(25,30,40,50),default=30)
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--rounds",type=int,default=8)
    parser.add_argument("--parallel",type=int,default=6)
    args=parser.parse_args()
    args.task="tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    source_files=("tworoom_geometry_gate.py","tworoom_certificate.py","tworoom_recovery.py","tworoom_recovery_suite.py",
                  "visual_two_probe.py","visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py",
                  "pusht_continual.py","pusht_data_bridge.py","pusht_witness.py","standard_visual.py","protection.py",
                  "propagation.py","run.py")
    sources={}
    for name in source_files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/tworoom_geometry_gate.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed,
                                       "geometries":GEOMETRIES})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"torch":torch.__version__,
              "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        started=time.perf_counter()
        try:
            result=trial(model,args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{**result,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,{g:{m:sum(r["success"]) for m,r in o["methods"].items()} for g,o in result["geometries"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
