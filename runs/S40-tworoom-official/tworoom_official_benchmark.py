"""Validate the native simulator on published TwoRoom trajectories before model updates."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_certificate import evaluate, position
from tworoom_recovery import ROTATION, SEEDS, training_set
from visual_actuator_context import ActionAdapter, evidence, fit, prepare_starts
from visual_two_probe import choose, cutoff


def verify(scene):
    env=sv.make_env("tworoom")
    errors=np.zeros((len(scene["episode"]),2))
    images=[]
    try:
        for i,commands in enumerate(scene["commands"]):
            for j,gain in enumerate((None,ROTATION)):
                bridge.initialize(env,scene,i,"tworoom")
                differences=[float(np.max(np.abs(position(env)-scene["states"][i,0])))]
                goal=env._target_img.permute(1,2,0).numpy()
                if j==0:
                    images.append(float(np.abs(goal.astype(np.int16)-scene["frames"][i].astype(np.int16)).mean()))
                for t,desired in enumerate(commands,1):
                    control=desired if gain is None else gain.T@desired
                    env.step(bridge.apply_gain(control,gain))
                    differences.append(float(np.max(np.abs(position(env)-scene["states"][i,t]))))
                errors[i,j]=max(differences)
                if np.linalg.norm(position(env)-scene["goal"][i])>=16:
                    raise RuntimeError("Published witness did not reach its goal in the original simulator")
    finally:
        env.close()
    return errors,images


def trial(base,scene,args,seed):
    errors,images=verify(scene)
    if errors.max()>1e-3:
        raise RuntimeError(f"Published replay mismatch {float(errors.max())}")
    stats=tuple(torch.as_tensor(scene[k],device=args.device) for k in ("norm_mean","norm_std"))
    records=training_set(seed)
    old=pc.record(base,stats,records,"train",None,args.device,"tworoom")
    fresh=pc.record(base,stats,records,"train",ROTATION,args.device,"tworoom")
    calibration=pc.record(base,stats,records,"old_test",None,args.device,"tworoom")
    identity=torch.eye(2,device=args.device)
    fixed=ActionAdapter(base,identity,stats)
    fits={"frozen":fixed}
    training_seconds={}
    for name in ("ft","er","mir"):
        began=time.perf_counter()
        dynamic=copy.deepcopy(base)
        pc.train(dynamic,fresh,old,name,args,seed+3189)
        fits[name]=ActionAdapter(dynamic,identity,stats)
        training_seconds[name]=time.perf_counter()-began
    begin=time.perf_counter()
    adapted=fit(base,fresh,stats,seed+3189,180)
    training_seconds["adapter"]=time.perf_counter()-begin
    pool=[fixed,adapted]
    states,action=calibration
    threshold=cutoff(evidence(pool,states[:,0],states[:,1],action[:,0]))
    outputs={name:{} for name in (*fits,"adapter")}
    for domain,gain in (("old",None),("new",ROTATION)):
        for name,model in fits.items():
            outputs[name][domain]=evaluate(base,[model],scene,args,seed+19,args.budget,gain=gain,directed=True)
        shared=prepare_starts(base,pool,scene,args,seed+19,gain,"planned",0)
        _,_,before,after,_,command,_=shared
        route=choose(evidence(pool,before,after,command),threshold)
        outputs["adapter"][domain]=evaluate(base,pool,scene,args,seed+19,5,shared,gain=gain,route=route,directed=True)
    if any(results[d]["projection_errors"] for results in outputs.values() for d in ("old","new")):
        raise RuntimeError("A rollout violated the certificate premise")
    return {"methods":outputs,"episodes":scene["episode"].tolist(),"episode_steps":scene["step"].tolist(),
            "max_replay_error_old_new":errors.tolist(),"mean_goal_image_pixel_differences":images,
            "trained_seconds":training_seconds}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S40-tworoom-official")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument("--samples",type=int,default=128)
    parser.add_argument("--rounds",type=int,default=12)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--budget",type=int,default=30)
    parser.add_argument("--updates",type=int,default=90)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--lr",type=float,default=.00035)
    args=parser.parse_args()
    args.task="tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    filenames=("tworoom_official_benchmark.py","tworoom_official_windows.py","tworoom_certificate.py","tworoom_recovery.py",
               "visual_two_probe.py","visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py",
               "pusht_continual.py","pusht_data_bridge.py","pusht_witness.py","standard_visual.py","protection.py",
               "propagation.py","run.py")
    sources={}
    for name in filenames:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/tworoom_official_benchmark.md").read_bytes())
    for seed in args.seeds:
        f=args.bundle/"tworoom"/"official_windows"/f"{seed}.npz"
        with np.load(f,allow_pickle=False) as data:
            scene=dict(data)
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed,
                                       "windows_sha256":hashlib.sha256(f.read_bytes()).hexdigest()})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"torch":torch.__version__,
              "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        started=time.perf_counter()
        try:
            result=trial(model,scene,args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{**result,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,{m:[sum(q[d]["success"]) for d in ("old","new")] for m,q in result["methods"].items()},
                  max(max(e) for e in result["max_replay_error_old_new"]),round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
