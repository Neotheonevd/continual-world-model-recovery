"""Compare online continuous inference and discrete context selection under hidden drift."""

import argparse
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
from tworoom_recovery import ALL_SEEDS, SEEDS, held_cases, training_set
from tworoom_recovery_suite import transform
from unseen_actuator import BatchAdapter
from visual_actuator_context import ActionAdapter, evidence, fit


def schedule(name,t):
    if name=="nominal":
        return 0.
    if name=="switch_return":
        return 90. if 12<=t<24 else 0.
    if name=="increasing":
        return float(np.clip(3.3*(t-5),0.,66.))
    return float(np.clip(78.-2.5*t,13.,78.))


def controller(base,bank,stats,case,args,seed,method):
    log=[]
    previous=None
    past=[]
    learned=None
    fitting_seconds=0.

    def update_matrix(source):
        nonlocal learned,fitting_seconds
        chosen=past[-source:]
        b=len(chosen)
        n=len(chosen[0][0])
        left,right,action=(torch.stack(series,dim=1) for series in zip(*chosen,strict=True))
        values=action.reshape(n*b,1,1,-1)
        left,right=(x.flatten(0,1) for x in (left,right))
        old=learned.detach()
        start=time.perf_counter()
        with torch.enable_grad():
            coefficient=nn.Parameter(old.clone())
            process=BatchAdapter(base,coefficient,stats)
            optimizer=torch.optim.Adam((coefficient,),lr=.035)
            weights=left.new_tensor([.7**k for k in range(b-1,-1,-1)])
            for _ in range(args.fit_steps):
                result=sv.rollout(process,left,values)[:,0,0]
                error=(result-right).square().mean(-1).reshape(n,b)
                loss=(error*weights).mean()+.03*(coefficient-old).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    coefficient.clamp_(-1.4,1.4)
        learned=coefficient.detach()
        fitting_seconds+=time.perf_counter()-start

    @torch.no_grad()
    def choose(_model,current,goal,_env,_bound,eligible,t,horizon):
        nonlocal previous,learned
        n=len(current)
        identity=current.new_tensor([[1.,0.],[0.,1.]])
        if learned is None:
            learned=identity.expand(n,-1,-1).clone()
        if previous is not None:
            before,actions=previous
            command=((actions-stats[0])/stats[1]).flatten(1)
            past.append((before,current,command))
        if method=="oracle":
            learned=current.new_tensor(transform(schedule(case,t))).expand(n,-1,-1).clone()
        elif past and method=="finite_bank":
            weighted=torch.stack([.58**i*evidence(bank,*block) for i,block in enumerate(reversed(past[-3:]))]).sum(0)
            matrices=torch.stack([m.matrix for m in bank])
            learned=matrices[weighted.argmin(-1)]
        elif past and method in ("history2","history4"):
            update_matrix(2 if method=="history2" else 4)
        estimate=current.new_tensor(transform(schedule(case,t)))
        indices=np.asarray(eligible,dtype=bool)
        errors=(learned-estimate).square().mean((-1,-2)).cpu().numpy()
        log.append({"time":t,"tracking_mse":float(errors[indices].mean()) if indices.any() else None})
        result=[]
        for start in range(0,n,args.parallel):
            batch=slice(start,start+args.parallel)
            rng=torch.Generator(device=args.device).manual_seed(seed*7231+t*311+start)
            planner=BatchAdapter(base,learned[batch],stats)
            plans=bridge.cem(planner,current[batch],goal[batch],args.samples,args.rounds,rng,horizon=horizon)
            result.append(sv.decode_actions(plans[:,0],*stats))
        actions=torch.cat(result)
        previous=current,actions
        return actions

    return choose,log,lambda:fitting_seconds


def positive_controls(scene,case,deadline):
    env=sv.make_env("tworoom")
    outcomes=[]
    try:
        for i,(nominal,) in enumerate(scene["witness_commands"]):
            bridge.initialize(env,scene,i,"tworoom")
            complete=False
            for t,a in enumerate(nominal[:deadline]):
                gain=transform(schedule(case,t))
                if bridge.step(env,[gain.T@a],gain):
                    complete=True
                    break
            outcomes.append(int(complete))
    finally:
        env.close()
    return outcomes


def trial(base,args,seed):
    data=training_set(seed)
    commands=torch.as_tensor(data["train_commands"],device=args.device)
    stats=commands.mean((0,1)),commands.std((0,1))
    identity=torch.eye(2,device=args.device)
    single=ActionAdapter(base,identity,stats)
    bank=[single]
    for degree in (45,90):
        records=pc.record(base,stats,data,"train",transform(degree),args.device,"tworoom")
        bank.append(fit(base,records,stats,seed+degree,120))
    scene,witness=held_cases(seed,args.trials,(38.,77.),True,generation_start=655000+5000*ALL_SEEDS.index(seed),
                             gains=(None,),return_commands=True,budget=args.budget)
    cases={}
    for case in ("nominal","switch_return","increasing","decreasing"):
        methods={}
        for method in ("frozen","finite_bank","history2","history4","oracle"):
            choose,trace,fit_time=controller(base,bank,stats,case,args,seed+97,method)
            start=time.perf_counter()
            result=evaluate(base,[single],scene,args,seed,args.budget,gain=lambda t:transform(schedule(case,t)),
                            directed=True,controller=choose)
            if result["projection_errors"]:
                raise RuntimeError("The continuous actuator schedule exceeded its speed premise")
            methods[method]={**result,"tracking":trace,"fitting_seconds":fit_time(),"seconds":time.perf_counter()-start}
        cases[case]={"methods":methods,"scripted_witness":positive_controls(scene,case,args.budget)}
    return {"cases":cases,"episodes":scene["episode"].tolist(),"original_witness_length":witness}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S49-tworoom-continuous-drift")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,choices=ALL_SEEDS,default=SEEDS[:2])
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--budget",type=int,choices=(20,25,30,40,50),default=30)
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--rounds",type=int,default=8)
    parser.add_argument("--parallel",type=int,default=6)
    parser.add_argument("--fit-steps",type=int,default=8)
    args=parser.parse_args()
    args.task="tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("tworoom_continuous_drift.py","tworoom_certificate.py","tworoom_recovery.py","tworoom_recovery_suite.py",
           "visual_two_probe.py","visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py",
           "pusht_continual.py","pusht_data_bridge.py","pusht_witness.py","standard_visual.py","protection.py",
           "propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/tworoom_continuous_drift.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed})
        metadata={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
                  "command":sys.argv,"torch":torch.__version__,
                  "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",metadata)
        started=time.perf_counter()
        try:
            result=trial(model,args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{**result,"seconds":elapsed})
            metadata["status"]="ok"
            print(seed,{case:{m:sum(v["success"]) for m,v in r["methods"].items()} for case,r in result["cases"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            metadata.update(status="error",error=repr(error))
            raise
        finally:
            metadata["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",metadata)


if __name__=="__main__":
    main()
