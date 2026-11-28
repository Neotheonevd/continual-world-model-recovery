"""Test recovery-selected replay during online reward-based actor adaptation."""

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

from actor_recovery_update import (DEADLINE, collect, evaluate, measured, observation, physics, replay_settings,
                                   starts, train)
import audit_reachability as reach
from run import write_json
import visual_data as vd


SEEDS=(2707,2711,2713,2719)


def policy_objective(actor,env,batch,args,rng,streams):
    state,previous,action=(x.copy() for x in batch)
    alive=np.ones(len(state),dtype=bool)
    scores,benefits,entropy,available=[],[],[],[]
    for t in range(DEADLINE):
        observed=measured(observation(state,previous,action,DEADLINE-t),rng,args.observation_noise)
        x=torch.as_tensor(observed,dtype=torch.float32,device=args.device)
        logits=actor(x)/args.temperature
        lp=logits.log_softmax(-1)
        p=lp.exp()
        hit=(streams[t] > p[:,0].detach().cpu().numpy()).astype(int)
        taken=torch.as_tensor(hit[:,None],device=args.device)
        scores.append(lp.gather(1,taken)[:,0])
        entropy.append(-(lp*p).sum(-1))
        available.append(alive.copy())
        action=2*hit-1
        previous,state=state,reach.advance(env,state,action)
        alive &= ~vd.failed("cartpole",state)
        centered=(1-np.clip(np.abs(state[:,1])/.21,0,1))
        benefits.append(alive*(1+.1*centered))
    alive=torch.as_tensor(np.stack(available),device=args.device)
    reward=torch.as_tensor(np.stack(benefits),device=args.device,dtype=torch.float32)
    returns=[]
    value=torch.zeros_like(reward[0])
    for r in reward.flip(0):
        value=r+.97*value
        returns.append(value)
    returns=torch.stack(returns[::-1])
    baseline=(returns*alive).sum(-1,keepdim=True)/alive.sum(-1,keepdim=True).clamp_min(1)
    advantage=(returns-baseline)*alive/DEADLINE
    loss=-(torch.stack(scores)*advantage).sum()/alive.sum().clamp_min(1)
    return loss-args.entropy*(torch.stack(entropy)*alive).sum()/alive.sum().clamp_min(1)


def fit(actor,reference,env,memory,method,args,seed):
    rng=np.random.default_rng(seed)
    actor_rng=np.random.default_rng(seed+4181)
    measure_rng=np.random.default_rng(seed+5131)
    optimizer=torch.optim.AdamW(actor.parameters(),lr=args.lr_rl)
    for _ in range(args.rl_updates):
        fresh=starts(env,rng,args.rollouts)
        choices=actor_rng.uniform(size=(DEADLINE,len(fresh[0])))
        loss=policy_objective(actor,env,fresh,args,measure_rng,choices)
        if memory is not None:
            pred=actor(memory[0])
            loss=loss+args.replay*nn.functional.cross_entropy(pred,memory[1])
            if method.endswith("distill"):
                with torch.no_grad():
                    teacher=reference(memory[0]).softmax(-1)
                loss=loss+args.weight*nn.functional.kl_div(pred.log_softmax(-1),teacher,reduction="batchmean")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(),1.)
        optimizer.step()


def trial(args,seed):
    old,new=physics(.80),physics(-.8,1.15,1.25)
    try:
        match=reach.verify((old,new),seed)
        source=collect(old,seed+31073,args.examples,args.device,args.observation_noise)
        memory=tuple(x[:args.memory] for x in source)
        torch.manual_seed(seed)
        width=source[0].shape[-1]
        reference=nn.Sequential(nn.Linear(width,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2)).to(args.device)
        train(reference,source,None,"pretrain",args,seed+97)
        choices=replay_settings(source,memory,reference,args,seed)
        critical=choices["mir_frontier_sampling"][1]
        uncertain=choices["mir_hard_sampling"][1]
        points={"pg":None,"uniform":memory,"uncertain":uncertain,"critical":critical,
                "uniform_distill":memory,"critical_distill":critical}
        fits={"old":reference,"random":None}
        times={}
        for method,buffer in points.items():
            start=time.perf_counter()
            candidate=copy.deepcopy(reference)
            fit(candidate,reference,new,buffer,method,args,seed+311)
            fits[method]=candidate
            times[method]=time.perf_counter()-start
        test=[starts(env,np.random.default_rng(seed+92387),args.trials) for env in (old,new)]
        results={name:{d:evaluate(model,env,q,seed+71,args.device,args.observation_noise)
                       for d,env,q in zip(("old","new"),(old,new),test,strict=True)}
                 for name,model in fits.items()}
        return {"methods":results,"training_times":times,"integration_error":match,
                "feasible_memory":{name:int(buf[2].sum()) for name,buf in points.items() if buf is not None},
                "memory_bytes":sum(x.element_size()*x.numel() for x in memory)}
    finally:
        old.close()
        new.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S35-cartpole-policy-gradient")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--examples",type=int,default=3400)
    parser.add_argument("--trials",type=int,default=240)
    parser.add_argument("--memory",type=int,default=16)
    parser.add_argument("--warmup",type=int,default=600)
    parser.add_argument("--batch",type=int,default=48)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--lr-rl",type=float,default=.002)
    parser.add_argument("--rl-updates",type=int,default=380)
    parser.add_argument("--rollouts",type=int,default=64)
    parser.add_argument("--replay",type=float,default=.03)
    parser.add_argument("--weight",type=float,default=.025)
    parser.add_argument("--entropy",type=float,default=.04)
    parser.add_argument("--temperature",type=float,default=1.4)
    parser.add_argument("--observation-noise",type=float,default=.28)
    parser.add_argument("--confirmation",action="store_true")
    args=parser.parse_args()
    args.allocation_test=True
    torch.set_num_threads(2)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("cartpole_policy_gradient.py","actor_recovery_update.py","audit_reachability.py","audit_recovery.py",
           "cartpole.py","visual_data.py","visual_pilot.py","visual_continual.py","balance.py","continual.py",
           "protection.py","propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    plan="cartpole_policy_gradient_confirm" if args.confirmation else "cartpole_policy_gradient"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**vars(args),"seed":seed,"deadline":DEADLINE})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"torch":torch.__version__,"hardware":args.device}
        write_json(part/"metadata.json",meta)
        started=time.perf_counter()
        try:
            result=trial(args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{**result,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,{k:[sum(r[d]["success"]) for d in ("old","new")] for k,r in result["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
