"""Evaluate an oracle-information guard on the same visual MPC candidate pool."""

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
from tworoom_certificate import evaluate
from tworoom_recovery import ROTATION, SEEDS, held_cases, training_set
from visual_actuator_context import ActionAdapter


def blocked(env,bound,actions,remaining):
    q=env.agent_position.clone()
    target=env.target_position
    for t,a in enumerate(actions[:remaining],1):
        control=torch.as_tensor(a,dtype=q.dtype).clamp(-1,1)
        q=env._apply_collisions(q,q+bound.speed*control)
        if float(torch.linalg.vector_norm(q-target))<bound.radius:
            return False
        if t==remaining or bound.directed_distance(q.numpy(),target.numpy())>remaining-t+1e-4:
            return True
    return False


def controller(args,seed,method):
    counts={"queries":0,"rejected_nominal":0,"fallbacks":0,"chosen_alternative":0}

    @torch.no_grad()
    def choose(model,state,goal,envs,bounds,eligible,t,horizon):
        output=[]
        rng=torch.Generator(device=args.device).manual_seed(seed*7711+t)
        control_rng=np.random.default_rng(seed*8173+t)
        for start in range(0,len(envs),args.parallel):
            stop=min(len(envs),start+args.parallel)
            x,z=state[start:stop],goal[start:stop]
            candidates=bridge.cem(model,x,z,args.samples,args.rounds,rng,horizon=horizon,return_elites=True)
            zoom=candidates.shape[1]
            fixed=torch.randn((len(x),args.backups,horizon,sv.BLOCK,2),device=args.device,generator=rng)
            fixed[:,:,1:]=candidates[:,:1,1:]
            candidates=torch.cat((candidates,fixed),dim=1)
            decoded=sv.decode_actions(candidates[:,:,0],model.mean,model.scale).cpu().numpy()
            final=sv.rollout(model,x,candidates.flatten(-2))[:,:,-1]
            ranks=(final-z[:,None]).square().sum(-1).argsort(-1).cpu().numpy()
            for offset,(env,bound,samples) in enumerate(zip(envs[start:stop],bounds[start:stop],decoded,strict=True)):
                if not eligible[start+offset]:
                    output.append(samples[0])
                    continue
                feasible=np.array([not blocked(env,bound,a,args.budget-t) for a in samples])
                if method=="elite_guard":
                    feasible[zoom:]=False
                elif method=="random_rejection":
                    rejected=int((~feasible).sum())
                    feasible[:]=True
                    feasible[control_rng.permutation(len(feasible))[:rejected]]=False
                counts["queries"]+=len(samples)
                best=0
                if not feasible[0]:
                    counts["rejected_nominal"]+=1
                    if method!="plain" and feasible.any():
                        rank=ranks[offset]
                        best=int(rank[feasible[rank]][0])
                        counts["chosen_alternative"]+=1
                    elif method!="plain":
                        counts["fallbacks"]+=1
                output.append(samples[best])
        return torch.as_tensor(np.asarray(output),device=args.device)

    return choose,counts


def trial(base,args,seed):
    data=training_set(seed)
    commands=torch.as_tensor(data["train_commands"],device=args.device)
    stats=commands.mean((0,1)),commands.std((0,1))
    old=pc.record(base,stats,data,"train",None,args.device,"tworoom")
    fresh=pc.record(base,stats,data,"train",ROTATION,args.device,"tworoom")
    model=copy.deepcopy(base)
    pc.train(model,fresh,old,"ft",args,seed+3189)
    adapted=ActionAdapter(model,torch.eye(2,device=args.device),stats)
    scenes,witness=held_cases(seed,args.trials,(38.,77.),True,generation_start=455000+5000*SEEDS.index(seed),
                              gains=(None,),budget=args.budget)
    results={}
    for method in ("plain","elite_guard","diverse_guard","random_rejection"):
        choose,counts=controller(args,seed,method)
        started=time.perf_counter()
        result=evaluate(base,[adapted],scenes,args,seed,args.budget,gain=None,directed=True,controller=choose)
        if result["projection_errors"]:
            raise RuntimeError("A reference rollout violates the continuous certificate")
        results[method]={**result,**counts,"seconds":time.perf_counter()-started}
    return {"methods":results,"witness_lengths":witness,"episodes":scenes["episode"].tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S37-tworoom-oracle")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--budget",type=int,default=30)
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--rounds",type=int,default=8)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--backups",type=int,default=12)
    parser.add_argument("--updates",type=int,default=90)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--lr",type=float,default=.00035)
    args=parser.parse_args()
    args.task="tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("tworoom_recovery_oracle.py","tworoom_certificate.py","tworoom_recovery.py","visual_two_probe.py",
           "visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py","pusht_continual.py",
           "pusht_data_bridge.py","pusht_witness.py","standard_visual.py","protection.py","propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/tworoom_recovery_oracle.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"torch":torch.__version__,
              "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        started=time.perf_counter()
        try:
            result=trial(base,args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{**result,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,{m:(sum(r["success"]),r["chosen_alternative"],r["fallbacks"]) for m,r in result["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
