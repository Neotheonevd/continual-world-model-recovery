"""Test coarsened action distribution distillation when safe choices are interchangeable."""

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

import audit_reachability as reach
import cartpole
from run import write_json
import visual_data as vd


FORCES=np.array([-1.,-.5,0.,.5,1.])
HORIZON=5
SEEDS=(3109,3119,3121,3137)


def margin(q):
    return 1-np.maximum(abs(q[...,0])/cartpole.POSITION,abs(q[...,1])/cartpole.ANGLE)


def bounds(env,states,horizon):
    all_safe,all_comfort,all_energy=[],[],[]
    for r in np.array_split(states,max(1,(len(states)+31)//32)):
        q=r[:,None]
        comfort=np.ones(q.shape[:-1])
        energy=np.zeros_like(comfort)
        k=len(FORCES)
        for _ in range(horizon):
            q=np.stack([reach.advance(env,q,u) for u in FORCES],axis=2).reshape(len(r),-1,4)
            comfort=np.minimum(np.repeat(comfort,k,axis=1),margin(q))
            energy=(energy[:,:,None]+np.square(FORCES)[None,None]).reshape(len(r),-1)
        margins=comfort.reshape(len(r),k,-1)
        feasible=margins>=0
        cost=(energy-.02*margin(q)).reshape(len(r),k,-1)
        all_safe.append(feasible.any(-1))
        all_comfort.append(margins.max(-1))
        all_energy.append(np.where(feasible,cost,np.inf).min(-1))
    return np.concatenate(all_safe),np.concatenate(all_comfort),np.concatenate(all_energy)


def inputs(state,left):
    q=state/np.array([2.4,.21,1.0,1.0])
    return np.column_stack((q,np.broadcast_to(left/HORIZON,len(state))))


def examples(env,count,seed,device,efficient):
    rng=np.random.default_rng(seed)
    q=cartpole.initial(count,rng)
    time_left=rng.integers(2,HORIZON+1,count)
    n=len(q)
    viable=np.zeros((n,len(FORCES)),dtype=bool)
    target=np.zeros(n,dtype=np.int64)
    for t in np.unique(time_left):
        selected=time_left==t
        label,comfortable,energy=bounds(env,q[selected],int(t))
        viable[selected]=label
        target[selected]=energy.argmin(-1) if efficient else comfortable.argmax(-1)
    keep=viable.any(-1)
    x=inputs(q,time_left).astype(np.float32)
    return tuple(torch.as_tensor(v[keep],device=device) for v in (x,target,~viable))


def update(actor,data,args,seed,method,archive=None,reference=None,steps=None):
    rng=torch.Generator(device=args.device).manual_seed(seed)
    opt=torch.optim.AdamW(actor.parameters(),lr=.001)
    for _ in range(args.updates if steps is None else steps):
        index=torch.randint(len(data[0]),(48,),device=args.device,generator=rng)
        objective=nn.functional.cross_entropy(actor(data[0][index]),data[1][index])
        if archive is not None:
            index=torch.randint(len(archive[0]),(48,),device=args.device,generator=rng)
            y=actor(archive[0][index]).log_softmax(-1)
            with torch.no_grad():
                p=reference(archive[0][index]).softmax(-1)
            if method=="complete":
                protection=nn.functional.kl_div(y,p,reduction="batchmean")
            elif method=="margin":
                mask=archive[2][index]
                unsafe=y.masked_fill(~mask,-torch.inf).max(-1).values
                safe=y.masked_fill(mask,-torch.inf).max(-1).values
                protection=torch.relu(args.margin+unsafe-safe).sum()/mask.any(-1).sum().clamp_min(1)
            else:
                mask=archive[2][index]
                before=(p*mask).sum(-1).clamp(1e-6,1-1e-6)
                after=(y.exp()*mask).sum(-1).clamp(1e-6,1-1e-6)
                protection=(before*(before.log()-after.log())+
                            (1-before)*(torch.log1p(-before)-torch.log1p(-after))).mean()
            objective=objective+args.weight*protection
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()


@torch.no_grad()
def evaluate(actor,env,initial,device):
    state=initial.copy()
    viable,_,_=bounds(env,state,HORIZON)
    initially=viable.any(-1)
    alive=np.ones(len(state),dtype=bool)
    certified=np.full(len(state),-1)
    death=np.full(len(state),-1)
    energy=np.zeros(len(state))
    marked=initially & ~viable.all(-1)
    probabilities=actor(torch.as_tensor(inputs(state,HORIZON),device=device,dtype=torch.float32)).softmax(-1).cpu().numpy()
    mass=(probabilities*~viable).sum(-1)
    bad_max=~viable[np.arange(len(state)),probabilities.argmax(-1)]
    for t in range(HORIZON):
        rows=np.flatnonzero(alive)
        if not len(rows):
            break
        x=torch.as_tensor(inputs(state[rows],HORIZON-t),device=device,dtype=torch.float32)
        action=actor(x).argmax(-1).cpu().numpy()
        lost=viable[rows].any(-1) & ~viable[rows,action]
        certified[rows[lost]]=t+1
        force=FORCES[action]
        energy[rows]+=force**2
        state[rows]=reach.advance(env,state[rows],force)
        dead=vd.failed("cartpole",state[rows])
        death[rows[dead]]=t+1
        alive[rows[dead]]=False
        if t+1<HORIZON and alive.any():
            viable[alive]=bounds(env,state[alive],HORIZON-t-1)[0]
    if np.any(alive & (certified>=0)):
        raise RuntimeError("A true successful trajectory failed exact force set evaluation")
    return {"success":alive.astype(int).tolist(),"first_irreversible":certified.tolist(),
            "initially_feasible":initially.astype(int).tolist(),"death_step":death.tolist(),
            "energy":energy.tolist(),"energy_success_only":float(energy[alive].mean()) if alive.any() else None,
            "energy_with_failure_penalty":float((energy+HORIZON*(~alive)).mean()),
            "first_step_informative":int(marked.sum()),
            "first_step_bad_argmax":int((bad_max & marked).sum()),
            "first_step_bad_action_mass":float(mass[marked].mean()) if marked.any() else None}


def verify(env,seed):
    rng=np.random.default_rng(seed)
    error=0.
    magnitude=env.force_mag
    for q,u in zip(cartpole.initial(120,rng),rng.choice(FORCES,120),strict=True):
        predicted=reach.advance(env,q,u)
        env.force_mag=abs(u)*magnitude
        vd.restore("cartpole",env,q)
        native=vd.advance("cartpole",env,1 if u>=0 else -1)
        env.force_mag=magnitude
        error=max(error,float(np.max(abs(native-predicted))))
    if error>1e-12:
        raise RuntimeError("The five-force implementation differs from native Gymnasium")
    return error


def trial(args,seed):
    env=cartpole.create(0.)
    try:
        match=verify(env,seed)
        old=examples(env,args.examples,seed+137,args.device,False)
        fresh=examples(env,args.examples,seed+731,args.device,True)
        torch.manual_seed(seed)
        ref=nn.Sequential(nn.Linear(5,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,len(FORCES))).to(args.device)
        update(ref,old,args,seed+671,"ft",steps=args.warmup)
        order=torch.arange(len(old[0]),device=args.device)
        mixed=((~old[2]).sum(-1)>1)&old[2].any(-1)
        selected=order[:args.memory]
        if args.frontier_buffer:
            priority=order[mixed][:args.memory//2]
            selected=torch.cat((priority,order[~torch.isin(order,priority)][:args.memory-len(priority)]))
        mem=tuple(x[selected] for x in old)
        fits={"frozen":ref}
        policies=("ft","complete","set","margin") if args.hard_margin else ("ft","complete","set")
        for name in policies:
            candidate=copy.deepcopy(ref)
            update(candidate,fresh,args,seed+593,name,None if name=="ft" else mem,ref)
            fits[name]=candidate
        q=cartpole.initial(args.trials,np.random.default_rng(seed+137701))
        results={m:evaluate(p,env,q,args.device) for m,p in fits.items()}
        frontier={}
        if args.frontier_buffer:
            proposals=cartpole.initial(11000,np.random.default_rng(seed+201611))
            available=bounds(env,proposals,HORIZON)[0].sum(-1)
            feasible=proposals[(available>1)&(available<len(FORCES))][:args.frontier_trials]
            if len(feasible)<args.frontier_trials:
                raise RuntimeError("Insufficient independent mixed-action boundary states")
            frontier={m:evaluate(p,env,feasible,args.device) for m,p in fits.items()}
        multi=((~mem[2]).sum(-1)>1)&mem[2].any(-1)
        return {"methods":results,"mixed_multi_action_memory":int(multi.sum()),"integration_error":match,
                "total_memory":len(mem[0]),"frontier":frontier}
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S45-cartpole-set-distillation")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--trials",type=int,default=280)
    parser.add_argument("--examples",type=int,default=1800)
    parser.add_argument("--memory",type=int,default=256)
    parser.add_argument("--warmup",type=int,default=700)
    parser.add_argument("--updates",type=int,default=500)
    parser.add_argument("--weight",type=float,default=1.)
    parser.add_argument("--frontier-buffer",action="store_true")
    parser.add_argument("--frontier-trials",type=int,default=128)
    parser.add_argument("--hard-margin",action="store_true")
    parser.add_argument("--margin",type=float,default=.6)
    args=parser.parse_args()
    torch.set_num_threads(2)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("cartpole_set_distillation.py","audit_reachability.py","audit_recovery.py","cartpole.py","visual_data.py",
           "visual_pilot.py","visual_continual.py","balance.py","continual.py","protection.py","propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    plan="cartpole_set_distillation_frontier" if args.frontier_buffer else "cartpole_set_distillation"
    if args.hard_margin:
        plan="cartpole_set_distillation_margin"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**vars(args),"seed":seed,"deadline":HORIZON,"forces":FORCES.tolist()})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"torch":torch.__version__,"hardware":args.device}
        write_json(part/"metadata.json",meta)
        started=time.perf_counter()
        try:
            result=trial(args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{**result,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,result["mixed_multi_action_memory"],
                  {m:(sum(v["success"]),round(v["energy_with_failure_penalty"],3)) for m,v in result["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
