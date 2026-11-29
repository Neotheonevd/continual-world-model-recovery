"""Extend time-to-recovery auditing to public PushT and Reacher trajectories."""

import argparse
from collections import deque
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
from visual_actuator_context import ActionAdapter
from visual_two_probe import plan


ROTATION=np.array([[0.,1.],[-1.,0.]],dtype=np.float32)
STAMPS=(0,5,10,20,30,40,50)
SEEDS=(2003,2011)


@torch.no_grad()
def execute(base,model,data,args,seed,goal,gain=None,prefix=None,*,delay=0):
    count=len(data["episode"])
    envs=[sv.make_env(args.task) for _ in range(count)]
    history=np.zeros((count,0,2),dtype=np.float32) if prefix is None else prefix
    start=history.shape[1]
    commands=[history]
    complete=[False]*count
    queues=[deque(np.zeros((delay,2))) for _ in envs]

    def issue(index, controls):
        if not delay:
            return bridge.step(envs[index],controls,gain)
        for action in controls:
            queues[index].append(action)
            if bridge.step(envs[index],[queues[index].popleft()],gain):
                return True
        return False

    try:
        for i,env in enumerate(envs):
            bridge.initialize(env,data,i,args.task)
            complete[i]=issue(i,history[i])
        for t in range(start,sv.BUDGET,sv.BLOCK):
            if all(complete):
                commands.append(np.zeros((count,sv.BUDGET-t,2),dtype=np.float32))
                break
            current=sv.encode(base,[sv.shown_frame(env) for env in envs],args.device)
            horizon=min(sv.HORIZON,(sv.BUDGET-t)//sv.BLOCK)
            selected=plan([model],current,goal,np.zeros(count,dtype=int),args,seed,t,horizon)[:,0].cpu().numpy()
            commands.append(selected)
            for i in range(count):
                if not complete[i]:
                    complete[i]=issue(i,selected[i])
        return [int(done) for done in complete],np.concatenate(commands,axis=1)
    finally:
        for env in envs:
            env.close()


def witness(scene,args):
    env=sv.make_env(args.task)
    settled=[]
    try:
        for i,commands in enumerate(scene["commands"]):
            route=[]
            for gain in (None,ROTATION):
                bridge.initialize(env,scene,i,args.task)
                equivalent=commands if gain is None else commands @ gain
                route.append(bridge.step(env,equivalent[:sv.BUDGET],gain))
            settled.append(route)
    finally:
        env.close()
    return settled


def trial(base,scene,training,args,seed):
    count=len(scene["episode"])
    witness_original=witness(scene,args)
    stats=tuple(torch.as_tensor(scene[k],device=args.device) for k in ("norm_mean","norm_std"))
    memory=pc.record(base,stats,training,"memory",None,args.device,args.task)
    newest=pc.record(base,stats,training,"train_0",ROTATION,args.device,args.task)
    adapted=copy.deepcopy(base)
    pc.train(adapted,newest,memory,"ft",args,seed+127)
    identity=torch.eye(2,device=args.device)
    frozen,ft=(ActionAdapter(model,identity,stats) for model in (base,adapted))
    goal=sv.encode(base,scene["frames"],args.device)
    reference,_=execute(base,frozen,scene,args,seed+17,goal)
    updated,commands=execute(base,ft,scene,args,seed+17,goal)
    frozen_shift,_=execute(base,frozen,scene,args,seed+17,goal,gain=ROTATION)
    updated_shift,_=execute(base,ft,scene,args,seed+17,goal,gain=ROTATION)
    open_ref=np.zeros((count,len(STAMPS)),dtype=bool)
    open_ref[:,0]=np.logical_or(reference,[x[0] for x in witness_original])
    open_ref[:,-1]=updated
    for j,t in enumerate(STAMPS[1:-1],1):
        rescued,_=execute(base,frozen,scene,args,seed+17,goal,prefix=commands[:,:t])
        open_ref[:,j]=rescued
    feasible=np.logical_or(open_ref[:,0],open_ref.any(-1))
    known_still=np.maximum.accumulate(open_ref[:,::-1],axis=1)[:,::-1]
    return {"frozen_nominal":reference,"updated_nominal":updated,"frozen_shift":frozen_shift,
            "updated_shift":updated_shift,"actual_initial_witness":witness_original,"checkpoints":STAMPS,
            "reference_success":open_ref.astype(int).tolist(),"verified_still_open":known_still.astype(int).tolist(),
            "initially_witnessed":feasible.astype(int).tolist(),"episodes":scene["episode"].tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--task",choices=("pusht","reacher"),required=True)
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--samples",type=int,default=160)
    parser.add_argument("--rounds",type=int,default=16)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--updates",type=int,default=110)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--lr",type=float,default=.00035)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("external_recovery_witnesses.py","tworoom_recovery.py","visual_two_probe.py","visual_actuator_context.py",
           "visual_recovery_pipeline.py","unseen_actuator.py","pusht_continual.py","pusht_data_bridge.py",
           "pusht_witness.py","standard_visual.py","protection.py","propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/external_recovery_witnesses.md").read_bytes())
    for seed in args.seeds:
        eval_path=args.bundle/args.task/"novel_eval"/f"{seed}.npz"
        train_path=args.bundle/args.task/"novel_train"/f"{seed}.npz"
        scene=bridge.load_windows(eval_path)
        training=pc.load(train_path)
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed,
                                       "eval_sha256":hashlib.sha256(eval_path.read_bytes()).hexdigest(),
                                       "train_sha256":hashlib.sha256(train_path.read_bytes()).hexdigest()})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"torch":torch.__version__,
              "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        started=time.perf_counter()
        try:
            result=trial(base,scene,training,args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{**result,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,args.task,{n:sum(result[n]) for n in ("frozen_nominal","updated_nominal","frozen_shift","updated_shift")},
                  np.sum(result["verified_still_open"],axis=0).tolist(),round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
