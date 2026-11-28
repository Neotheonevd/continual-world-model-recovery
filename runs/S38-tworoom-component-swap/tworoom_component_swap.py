"""Swap scene-conditioned actor and dynamics updates in one visual control stack."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_certificate import evaluate
from tworoom_recovery import ROTATION, SEEDS, held_cases, training_set
from visual_actuator_context import ActionAdapter


def demonstrations(base,scenes,domain,args):
    env=sv.make_env("tworoom")
    start,goal,controls=[],[],[]
    gain=None if domain==0 else ROTATION
    try:
        for i,paths in enumerate(scenes["witness_commands"]):
            commands=np.asarray(paths[domain],dtype=np.float32)
            bridge.initialize(env,scenes,i,"tworoom")
            for t in range(0,len(commands),sv.BLOCK):
                move=commands[t:t+sv.BLOCK]
                start.append(sv.shown_frame(env).copy())
                goal.append(scenes["frames"][i])
                controls.append(np.pad(move,((0,sv.BLOCK-len(move)),(0,0))).flatten())
                if bridge.step(env,move,gain):
                    break
    finally:
        env.close()
    encode=lambda frames:torch.cat([sv.encode(base,frames[i:i+60],args.device) for i in range(0,len(frames),60)])
    source,target=encode(start),encode(goal)
    inputs=torch.cat((source,target,target-source),dim=-1)
    return inputs,torch.as_tensor(np.stack(controls),device=args.device)


def fit_actor(actor,data,center,scale,args,seed):
    x,y=data
    x=(x-center)/scale
    rng=torch.Generator(device=args.device).manual_seed(seed)
    optimizer=torch.optim.AdamW(actor.parameters(),lr=.001)
    for _ in range(args.actor_updates):
        rows=torch.randint(len(x),(64,),device=args.device,generator=rng)
        value=nn.functional.mse_loss(actor(x[rows]),y[rows])
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()


def decision(actor,center,scale,args,seed,refine):
    @torch.no_grad()
    def choose(model,state,goal,_env,_bounds,_eligible,t,horizon):
        x=torch.cat((state,goal,goal-state),dim=-1)
        output=actor((x-center)/scale).view(len(x),sv.BLOCK,2)
        if not refine:
            return output
        plan=((output-model.mean)/model.scale)[:,None].expand(-1,horizon,-1,-1)
        rng=torch.Generator(device=args.device).manual_seed(seed*7231+t)
        result=[]
        for i in range(0,len(goal),args.parallel):
            j=i+args.parallel
            solved=bridge.cem(model,state[i:j],goal[i:j],args.samples,args.rounds,rng,plan[i:j],horizon=horizon)
            result.append(sv.decode_actions(solved[:,0],model.mean,model.scale))
        return torch.cat(result)
    return choose


def trial(base,args,seed):
    index=SEEDS.index(seed)
    demos,_=held_cases(seed,96,(38.,77.),True,generation_start=490000+5000*index,return_commands=True)
    scenes,witness=held_cases(seed,args.trials,(38.,77.),True,generation_start=520000+5000*index,budget=args.budget)
    old,new=(demonstrations(base,demos,i,args) for i in range(2))
    center,scale=old[0].mean(0),old[0].std(0).clamp_min(.04)
    torch.manual_seed(seed)
    actor=nn.Sequential(nn.Linear(len(center),128),nn.GELU(),nn.Linear(128,64),nn.GELU(),
                        nn.Linear(64,2*sv.BLOCK),nn.Tanh()).to(args.device)
    fit_actor(actor,old,center,scale,args,seed+7161)
    updated_actor=copy.deepcopy(actor)
    fit_actor(updated_actor,new,center,scale,args,seed+8171)
    records=training_set(seed)
    raw=torch.as_tensor(records["train_commands"],device=args.device)
    stats=raw.mean((0,1)),raw.std((0,1))
    novel=pc.record(base,stats,records,"train",ROTATION,args.device,"tworoom")
    latest=copy.deepcopy(base)
    pc.train(latest,novel,None,"ft",args,seed+3189)
    identity=torch.eye(2,device=args.device)
    old_dyn=ActionAdapter(base,identity,stats)
    new_dyn=ActionAdapter(latest,identity,stats)
    choices={"frozen":(actor,old_dyn,True),"actor_update":(updated_actor,old_dyn,True),
             "model_update":(actor,new_dyn,True),"joint_update":(updated_actor,new_dyn,True),
             "only_actor_frozen":(actor,old_dyn,False),"only_actor_update":(updated_actor,old_dyn,False)}
    report={}
    for name,(pred,dyn,refine) in choices.items():
        report[name]={}
        for domain,phys in (("old",None),("new",ROTATION)):
            choose=decision(pred,center,scale,args,seed,refine)
            output=evaluate(base,[dyn],scenes,args,seed,args.budget,gain=phys,directed=True,controller=choose)
            if output["projection_errors"]:
                raise RuntimeError("A controller violated the speed premise")
            report[name][domain]=output
    return {"methods":report,"witness_lengths":witness,"demos":[len(old[0]),len(new[0])],"episodes":scenes["episode"].tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S38-tworoom-component-swap")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS[:2])
    parser.add_argument("--trials",type=int,default=16)
    parser.add_argument("--budget",type=int,default=30)
    parser.add_argument("--actor-updates",type=int,default=480)
    parser.add_argument("--updates",type=int,default=90)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--lr",type=float,default=.00035)
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--rounds",type=int,default=8)
    parser.add_argument("--parallel",type=int,default=8)
    args=parser.parse_args()
    args.task="tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources={}
    files=("tworoom_component_swap.py","tworoom_certificate.py","tworoom_recovery.py","visual_two_probe.py",
           "visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py","pusht_continual.py",
           "pusht_data_bridge.py","pusht_witness.py","standard_visual.py","protection.py","propagation.py","run.py")
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/tworoom_component_swap.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed})
        meta={"status":"running","sources":sources,"command":sys.argv,"torch":torch.__version__,
              "started":datetime.now(timezone.utc).isoformat(),
              "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        started=time.perf_counter()
        try:
            results=trial(model,args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{**results,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,{m:[sum(q[d]["success"]) for d in ("old","new")] for m,q in results["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
