"""Test recovery-aware memory on exactly enumerable Acrobot swing-up goals."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from actor_recovery_update import diagonal_fisher, measured, replay_settings, train
from run import write_json


HORIZON = 6
SEEDS = (2503,2521,2531,2539)


def environment(mass,polarity):
    env=gym.make("Acrobot-v1").unwrapped
    env.LINK_MASS_2 = mass
    env.AVAIL_TORQUE = [-polarity,0.,polarity]
    env.reset(seed=1)
    return env


def derivative(env,q,torque):
    a,b,w1,w2=np.moveaxis(q,-1,0)
    m1,m2=env.LINK_MASS_1,env.LINK_MASS_2
    l,c1,c2=env.LINK_LENGTH_1,env.LINK_COM_POS_1,env.LINK_COM_POS_2
    inertia=env.LINK_MOI
    sin_b,cos_b=np.sin(b),np.cos(b)
    d1=m1*c1**2+m2*(l**2+c2**2+2*l*c2*cos_b)+2*inertia
    d2=m2*(c2**2+l*c2*cos_b)+inertia
    phi2=m2*c2*9.8*np.cos(a+b-np.pi/2)
    phi1=-m2*l*c2*(w2**2+2*w2*w1)*sin_b+(m1*c1+m2*l)*9.8*np.cos(a-np.pi/2)+phi2
    dd2=(torque+d2/d1*phi1-m2*l*c2*w1**2*sin_b-phi2)/(m2*c2**2+inertia-d2**2/d1)
    dd1=-(d2*dd2+phi1)/d1
    return np.stack((w1,w2,dd1,dd2),axis=-1)


def advance(env,q,action):
    return advance_torque(env,q,np.asarray(env.AVAIL_TORQUE)[action])


def advance_torque(env,q,torque):
    dt=env.dt
    k1=derivative(env,q,torque)
    k2=derivative(env,q+.5*dt*k1,torque)
    k3=derivative(env,q+.5*dt*k2,torque)
    k4=derivative(env,q+dt*k3,torque)
    future = q+dt/6*(k1+2*k2+2*k3+k4)
    future[...,:2]=(future[...,:2]+np.pi)%(2*np.pi)-np.pi
    limit=np.array([env.MAX_VEL_1,env.MAX_VEL_2])
    future[...,2:]=np.clip(future[...,2:],-limit,limit)
    return future


def height(q):
    a,b=q[...,0],q[...,1]
    return -np.cos(a)-np.cos(a+b)


def sample(env,count,seed):
    rng=np.random.default_rng(seed)
    previous=rng.uniform([-np.pi,-np.pi,-4.5,-8.],[np.pi,np.pi,4.5,8.],size=(count,4))
    issued=rng.integers(0,3,count)
    q=advance(env,previous,issued)
    keep=(height(previous)<=1)&(height(q)<=1)
    return q[keep],previous[keep],issued[keep]


def verify(env,seed):
    q,_,issued=sample(env,256,seed)
    error=0.
    for s,a in zip(q,issued,strict=True):
        forecast=advance(env,s,a)
        env.state=s.copy()
        _,_,real,_,_=env.step(a)
        error=max(error,float(np.max(np.abs(env.state-forecast))))
        if real != (height(forecast)>1):
            raise RuntimeError("Exact enumerator and Acrobot disagree on success")
    if error>1e-10:
        raise RuntimeError(f"Acrobot dynamics do not match, error {error}")
    return error


def peaks(env,states,horizon):
    parts=[]
    for group in np.array_split(states,max(1,(len(states)+39)//40)):
        q=group[:,None]
        maxima=np.full(q.shape[:-1],-np.inf)
        for _ in range(horizon):
            q=np.stack([advance(env,q,a) for a in range(3)],axis=2).reshape(len(group),-1,4)
            maxima=np.maximum(np.repeat(maxima,3,axis=1),height(q))
        parts.append(maxima.reshape(len(group),3,-1).max(-1))
    return np.concatenate(parts)


def observe(q,last,action,time_left):
    angles=q[:,:2]
    return np.column_stack((np.cos(angles),np.sin(angles),q[:,2:]/[5.,9.],
                            (q[:,2:]-last[:,2:])/[2.5,4.],action-1,
                            np.broadcast_to(time_left/HORIZON,len(q))))


def collect(env,args,seed):
    q,previous,issued=sample(env,args.examples,seed)
    rng=np.random.default_rng(seed+13)
    deadlines=rng.integers(3,HORIZON+1,len(q))
    maximum=np.empty((len(q),3))
    for deadline in np.unique(deadlines):
        selected=deadlines==deadline
        maximum[selected]=peaks(env,q[selected],int(deadline))
    valid=maximum>1
    eligible=valid.any(-1)
    x=measured(observe(q,previous,issued,deadlines),rng,args.observation_noise)
    tensors=(x[eligible].astype(np.float32),maximum.argmax(-1)[eligible],
             (valid.sum(-1)==1)[eligible],~valid[eligible])
    return tuple(torch.as_tensor(a,device=args.device) for a in tensors)


def frontier_starts(env,count,seed):
    chunks=[]
    collected=0
    for offset in range(48):
        triple=sample(env,1024,seed+1777*offset)
        critical=(peaks(env,triple[0],HORIZON)>1).sum(-1)==1
        selected=tuple(x[critical] for x in triple)
        chunks.append(selected)
        collected+=len(selected[0])
        if collected>=count:
            return tuple(np.concatenate(sets,axis=0)[:count] for sets in zip(*chunks,strict=True))
    raise RuntimeError(f"Only found {collected} physically decision-critical starts")


@torch.no_grad()
def update_risk(old,reference,preview,args,seed):
    x,y,_,unviable=old
    before=reference(x)
    after=preview(x)
    bad_risk=((after.softmax(-1)-before.softmax(-1))*unviable).sum(-1)
    predictive=nn.functional.cross_entropy(after,y,reduction="none")-nn.functional.cross_entropy(before,y,reduction="none")
    rng=torch.Generator(device=before.device).manual_seed(seed+718)
    order=torch.randperm(len(x),device=before.device,generator=rng)
    n=args.memory//2
    controls={}
    for name,priority in (("mir_risk_sampling",bad_risk),("mir_loss_sampling",predictive)):
        chosen=priority.topk(n).indices
        fill=order[~torch.isin(order,chosen)][:args.memory-n]
        rows=torch.cat((chosen,fill))
        controls[name]=("mir",tuple(value[rows] for value in old))
    controls["mir_risk_legal_mass"]=("mir_legal_mass",controls["mir_risk_sampling"][1])
    return controls


@torch.no_grad()
def evaluate(actor,env,initial,args,seed):
    state,previous,issued=(x.copy() for x in initial)
    rng=np.random.default_rng(seed+93)
    actor_rng=np.random.default_rng(seed+9)
    complete=np.full(len(state),-1,dtype=int)
    first_lost=np.full(len(state),-1,dtype=int)
    affordance=peaks(env,state,HORIZON)>1
    feasible=affordance.any(-1)
    opportunities=0
    for t in range(HORIZON):
        rows=np.flatnonzero(complete<0)
        if not len(rows):
            break
        x=measured(observe(state,previous,issued,HORIZON-t),rng,args.observation_noise)[rows]
        if actor is None:
            action=actor_rng.integers(0,3,len(rows))
        else:
            action=actor(torch.as_tensor(x,device=args.device,dtype=torch.float32)).argmax(-1).cpu().numpy()
        can=affordance[rows].any(-1)
        loses=can & ~affordance[rows,action]
        first_lost[rows[loses]]=t+1
        opportunities+=int(can.sum())
        previous[rows]=state[rows]
        issued[rows]=action
        state[rows]=advance(env,state[rows],action)
        complete[rows[height(state[rows])>1]]=t+1
        alive=complete<0
        if t+1<HORIZON and alive.any():
            affordance[alive]=peaks(env,state[alive],HORIZON-t-1)>1
    success=complete>=0
    if np.any(success & (first_lost>=0)) or np.any(success & ~feasible):
        raise RuntimeError("An exhaustive negative label was contradicted by execution")
    return {"success":success.astype(int).tolist(),"initially_feasible":feasible.astype(int).tolist(),
            "success_steps":complete.tolist(),"first_irreversible":first_lost.tolist(),
            "death_step":np.where(success,-1,HORIZON).tolist(),"decision_opportunities":opportunities}


def trial(args,seed):
    envs=(environment(1.,1.),environment(1.55,-1.2))
    try:
        error=max(verify(env,seed+671) for env in envs)
        old,new=(collect(env,args,seed+offset) for env,offset in zip(envs,(12001,24217),strict=True))
        split=[sample(env,args.trials,seed+7121) for env in envs]
        torch.manual_seed(seed)
        actor=nn.Sequential(nn.Linear(old[0].shape[-1],64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,3)).to(args.device)
        warmup=old
        if args.frontier_trials:
            warmup=tuple(torch.cat((x,x[old[2]].repeat_interleave(3,dim=0))) for x in old)
        train(actor,warmup,None,"pretrain",args,seed+97)
        memory=tuple(x[:args.memory] for x in old)
        fisher=diagonal_fisher(actor,memory)
        controls={"old":actor,"random":None}
        settings=replay_settings(old,memory,actor,args,seed)
        duration={}
        if args.risk_allocation:
            started=time.perf_counter()
            preview=copy.deepcopy(actor)
            train(preview,new,memory,"ft",args,seed+521,actor,fisher)
            duration["ft"]=time.perf_counter()-started
            controls["ft"]=preview
            del settings["ft"]
            settings.update(update_risk(old,actor,preview,args,seed))
        for name,(method,archive) in settings.items():
            started=time.perf_counter()
            updated=copy.deepcopy(actor)
            train(updated,new,archive,method,args,seed+521,actor,fisher)
            duration[name]=time.perf_counter()-started
            controls[name]=updated
        results={name:{d:evaluate(model,env,start,args,seed+31) for d,env,start in zip(("old","new"),envs,split,strict=True)}
                 for name,model in controls.items()}
        focused={}
        if args.frontier_trials:
            qualified=[frontier_starts(env,args.frontier_trials,seed+17731) for env in envs]
            focused={name:{d:evaluate(model,env,start,args,seed+41) for d,env,start in zip(("old","new"),envs,qualified,strict=True)}
                     for name,model in controls.items()}
        return {"methods":results,"frontier_methods":focused,"train_seconds":duration,"integration_error":error,
                "memory_bytes":sum(x.numel()*x.element_size() for x in memory),
                "examples":{"old":len(old[0]),"new":len(new[0]),"old_exact_critical":int(old[2].sum())},
                "critical_counts":{name:int(archive[2].sum()) for name,(_,archive) in settings.items()}}
    finally:
        for env in envs:
            env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S29-acrobot-actor-recovery")
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--examples",type=int,default=6500)
    parser.add_argument("--trials",type=int,default=400)
    parser.add_argument("--memory",type=int,default=16)
    parser.add_argument("--warmup",type=int,default=1300)
    parser.add_argument("--updates",type=int,default=700)
    parser.add_argument("--batch",type=int,default=48)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--replay",type=float,default=.5)
    parser.add_argument("--weight",type=float,default=.25)
    parser.add_argument("--margin",type=float,default=.8)
    parser.add_argument("--ewc",type=float,default=60.)
    parser.add_argument("--observation-noise",type=float,default=.18)
    parser.add_argument("--frontier-trials",type=int,default=0)
    parser.add_argument("--risk-allocation",action="store_true")
    args=parser.parse_args()
    args.allocation_test=True
    torch.set_num_threads(2)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    filenames=("acrobot_recovery.py","actor_recovery_update.py","audit_reachability.py","audit_recovery.py","cartpole.py",
               "visual_data.py","visual_pilot.py","visual_continual.py","balance.py","continual.py","protection.py",
               "propagation.py","run.py")
    sources={}
    for name in filenames:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    plan="acrobot_recovery_frontier" if args.frontier_trials else "acrobot_recovery"
    if args.risk_allocation:
        plan="acrobot_recovery_risk"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        folder=root/str(seed)
        folder.mkdir()
        write_json(folder/"config.json",{**vars(args),"seed":seed,"deadline":HORIZON})
        meta={"status":"running","sources":sources,"command":sys.argv,"torch":torch.__version__,
              "started":datetime.now(timezone.utc).isoformat(),"hardware":args.device}
        write_json(folder/"metadata.json",meta)
        started=time.perf_counter()
        try:
            result=trial(args,seed)
            elapsed=time.perf_counter()-started
            write_json(folder/"metrics.json",{**result,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,result["examples"],{m:[sum(v[d]["success"]) for d in ("old","new")] for m,v in result["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(folder/"metadata.json",meta)


if __name__=="__main__":
    main()
