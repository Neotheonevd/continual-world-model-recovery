"""Cumulative continual model learning with fixed, action-covered MPC pools."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.func import grad, jvp, vmap

from cartpole_critical import CFG, cartpole, reach, unpack, flatten, balance, failed
from cartpole_search_critical import SOURCE_NAMES, run_record
from critical_margin import correct
from propagation import StepModel, step
from run import transition

SEEDS=(701,709,719,727,733,739)
METHODS=("sgd","replay","shrink","critical","repair")
CUES=(-.8,-.35,.05,.6,.95)
PHASES=(0,1,2,3,4,0)
BATCH=24
HISTORY=12
WIDTH=64
LR=.09
INITIAL_STEPS=144
BLOCK_STEPS=24
BLOCKS=2
PER_ACTION=8
POINT_GOALS=((.52,0),(0,.52),(-.52,0),(0,-.52),(.38,.38))
NAMES=("East","North","West","South","North-east")


class PointModel(nn.Module):
    """Learn all velocity dynamics, with known position integration and wall geometry."""
    def __init__(self,width):
        super().__init__()
        self.model=nn.Sequential(nn.Linear(9,width),nn.SiLU(),
                                 nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))

    def forward(self,s,a,c):
        pos,velocity=s[...,:2],s[...,2:]
        off=pos-.18*c
        wall=(off.abs()-.65).clamp_min(0.)*off.sign()
        next_velocity=velocity+self.model(torch.cat((s,a,c,wall),dim=-1))
        return torch.cat((pos+.36*next_velocity,next_velocity),dim=-1)


def initial_steps(family):
    return 576 if family=="point" else INITIAL_STEPS


def block_steps(family):
    return 96 if family=="point" else BLOCK_STEPS


def model_for(family):
    return PointModel(WIDTH) if family=="point" else StepModel(WIDTH)


@dataclass
class PhysicalTask:
    family:str
    task:int

    def __post_init__(self):
        self.cue=CUES[self.task]
        self.goal=np.array(POINT_GOALS[self.task] if self.family=="point" else (0.,0.),dtype=np.float32)
        self.env=cartpole.create(self.cue) if self.family=="cartpole" else None
        theta=np.pi/2*self.cue
        self.rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        self.actions=np.array([[-1,0],[1,0]] if self.family=="cartpole" else
                              [[0,0],[1,0],[-1,0],[0,1],[0,-1]],dtype=np.float32)
        self.horizon=8 if self.family=="cartpole" else 5
        self.deadline=32

    def initial(self,n,rng,train=False):
        if self.family=="cartpole":
            return cartpole.initial(n,rng)
        if train:
            return rng.uniform(-.85,.85,(n,4))
        # Keep the start independent of the target and vary initial velocity.
        state=rng.uniform(-.28,.28,(n,4))
        state[:,2:]*=.5
        return state

    def advance(self,s,commands):
        if self.family=="cartpole":
            return reach.advance(self.env,s,commands[...,0])
        a=commands@self.rotation.T
        p,v=s[...,:2],s[...,2:]
        rot=np.stack((-p[...,1],p[...,0]),axis=-1)
        offset=p-.18*self.cue
        wall=np.maximum(np.abs(offset)-.65,0)
        force=a*(.9+.30*self.cue)+.85*self.cue*rot-3.7*wall*np.sign(offset)
        v=(.93-.11*self.cue)*v+.24*force
        return np.concatenate((p+.36*v,v),axis=-1)

    def terminal(self,s,t):
        if self.family=="cartpole":
            fail=failed("cartpole",s)
            return (~fail)&(t==self.deadline),fail
        success=np.linalg.norm(s[:,:2]-self.goal,axis=-1)<=.15
        return success,(~success)&(t==self.deadline)

    def cost(self,path,goal):
        if self.family=="cartpole":
            return cartpole.cost(path)
        endpoint=path[...,-1,:]
        dist=(endpoint[...,:2]-goal[:,None,:]).square().sum(-1)
        speed=endpoint[...,2:].square().sum(-1)
        # Near the goal, lower terminal speed is preferred.
        return dist+.025*speed

    def close(self):
        if self.env is not None:self.env.close()


def dataset(task,n,seed):
    rng=np.random.default_rng(seed)
    s=task.initial(n,rng,train=True)
    actions=task.actions[rng.integers(len(task.actions),size=(n,HISTORY))]
    states=[s]
    for i in range(HISTORY):
        s=task.advance(s,actions[:,i])
        states.append(s)
    return (torch.tensor(np.stack(states,1)[:,None],dtype=torch.float32),
            torch.tensor(actions[:,None],dtype=torch.float32),
            torch.full((n,1,1),task.cue),
            torch.tensor(np.repeat(task.goal[None],n,0)))


def params_at(vector,template,train=False):
    return {k:x.detach().requires_grad_(train) for k,x in unpack(vector,template).items()}


def cat_data(items):
    return tuple(torch.cat(p) for p in zip(*items))


def slice_data(data,idx):
    return tuple(x[idx] for x in data)


def propose(net,params,data,old_memory,seed,replay,block,steps=BLOCK_STEPS):
    rng=np.random.default_rng(seed)
    after=params
    for j in range(steps):
        i=(block*steps+j)*BATCH
        fresh=slice_data(data,slice(i,i+BATCH))
        if replay and old_memory is not None:
            m=len(old_memory[0])
            ids=rng.choice(m,size=BATCH//2,replace=False)
            fresh=cat_data((fresh,slice_data(old_memory,ids)))
        after=step(net,after,fresh,0,len(fresh[0]),LR)
    return flatten(after).detach()-flatten(params).detach()


class Scene:
    """Multiple physical tasks, fixed candidates and exogenous randomness per episode/time."""
    def __init__(self,tasks,which,n,seed):
        self.tasks=tasks
        self.which=np.asarray(which)
        self.spec=tasks[0]
        self.task_ids=np.repeat(self.which,n)
        self.n=len(self.task_ids)
        self.n_per=n
        self.T=self.spec.deadline
        self.H=self.spec.horizon
        self.A=len(self.spec.actions)
        self.K=self.A*PER_ACTION
        rng=np.random.default_rng(seed)
        self.initial=np.concatenate([tasks[j].initial(n,rng) for j in which])
        self.goal=torch.tensor(np.stack([tasks[j].goal for j in self.task_ids]))
        self.cue=torch.tensor([[tasks[j].cue]for j in self.task_ids],dtype=torch.float32)
        idx=rng.integers(self.A,size=(self.T,self.n,self.K,self.H),dtype=np.int16)
        idx[:,:,:,0]=np.repeat(np.arange(self.A),PER_ACTION)
        self.bank=torch.tensor(self.spec.actions[idx],dtype=torch.float32)

    def advance(self,s,rows,actions):
        out=np.empty_like(s)
        command=self.spec.actions[actions]
        indexes=self.task_ids[rows]
        for j in np.unique(indexes):
            use=indexes==j
            out[use]=self.tasks[j].advance(s[use],command[use])
        return out

    def terminal(self,s,rows,t):
        win=np.zeros(len(rows),bool)
        die=np.zeros(len(rows),bool)
        indexes=self.task_ids[rows]
        for j in np.unique(indexes):
            use=indexes==j
            win[use],die[use]=self.tasks[j].terminal(s[use],t)
        return win,die

    def costs(self,net,params,states,rows,bank):
        s=torch.as_tensor(states,dtype=torch.float32)
        k=bank.shape[1]
        cue=self.cue[rows]
        path=balance.path(net,params,s[:,None,:].expand(-1,k,-1),bank,
                          cue[:,None,:].expand(-1,k,-1))
        return self.spec.cost(path,self.goal[rows])

    @torch.no_grad()
    def act(self,net,params,state,rows,t):
        actions=[]
        for start in range(0,len(rows),128):
            ins=slice(start,start+128)
            r=rows[ins]
            costs=self.costs(net,params,state[ins],r,self.bank[t,r])
            actions.append((costs.argmin(1)//PER_ACTION).numpy())
        return np.concatenate(actions) if actions else np.empty(0,int)

    @torch.no_grad()
    def rollout(self,net,params,subset=None,archive=False,examples=False):
        r=np.arange(self.n) if subset is None else np.asarray(subset,dtype=int)
        states=self.initial[r].copy()
        active=np.ones(len(r),bool)
        success=np.zeros(len(r),bool)
        history=np.empty((self.T,len(r),4)) if archive else None
        actions=np.full((self.T,len(r)),-1,dtype=int) if archive else None
        trace={}
        if examples:
            for j in np.unique(self.task_ids[r]):
                idx=int(np.flatnonzero(self.task_ids[r]==j)[0])
                trace[j]=(idx,[states[idx].tolist()],[])
        for t in range(self.T):
            live=np.flatnonzero(active)
            if not len(live):break
            row=r[live]
            if archive:history[t,live]=states[live]
            a=self.act(net,params,states[live],row,t)
            if archive:actions[t,live]=a
            states[live]=self.advance(states[live],row,a)
            win,die=self.terminal(states[live],row,t+1)
            success[live[win]]=True
            if examples:
                for j,(idx,seq,acts) in trace.items():
                    k=np.flatnonzero(live==idx)
                    if len(k):
                        seq.append(states[idx].tolist())
                        acts.append(int(a[k[0]]))
            active[live[win|die]]=False
        out=dict(success=success)
        if archive:out.update(states=history,actions=actions)
        if examples:
            out["examples"]={str(j):dict(states=seq,actions=acts,success=bool(success[idx]),
                                  scene_row=int(r[idx]))for j,(idx,seq,acts) in trace.items()}
        return out

    @torch.no_grad()
    def labels(self,net,params,rows):
        """Force one action at its absolute time, then run the same old MPC."""
        n=len(rows)
        harm=np.ones(n,bool)
        times=np.asarray([x[0]for x in rows])
        originals=np.asarray([x[1]for x in rows])
        states_in=np.asarray([x[2]for x in rows])
        alt=np.asarray([x[3]for x in rows])
        branch=np.empty(0,dtype=int)
        states=np.empty((0,4))
        for t in range(self.T):
            if len(branch):
                episode=originals[branch]
                a=self.act(net,params,states,episode,t)
                states=self.advance(states,episode,a)
            born=np.flatnonzero(times==t)
            if len(born):
                episode=originals[born]
                first=self.advance(states_in[born],episode,alt[born])
                states=np.vstack((states,first))
                branch=np.concatenate((branch,born))
            if len(branch):
                win,die=self.terminal(states,originals[branch],t+1)
                harm[branch[win]]=False
                alive=~(win|die)
                states=states[alive]
                branch=branch[alive]
        return harm


def candidate_rows(scene,net,base,v,d,trace,proposal=False):
    eligible=trace["success"]
    t,r=np.where((trace["actions"]>=0)&eligible[None,:])
    rows=[]
    for begin in range(0,len(t),128):
        sl=slice(begin,begin+128)
        times,ids=t[sl],r[sl]
        states=trace["states"][times,ids]
        bank=scene.bank[times,ids]
        values,derivative=jvp(lambda x:scene.costs(net,unpack(x,base),states,ids,bank),(v,),(d,))
        # Anchor the winning first group to the actually executed action.
        primal=scene.costs(net,base,states,ids,bank).detach()
        if not torch.allclose(values,primal,atol=2e-6,rtol=2e-5):
            raise AssertionError("JVP primal mismatch")
        grouped=primal.reshape(len(ids),scene.A,PER_ACTION)
        best=grouped.argmin(2)+PER_ACTION*torch.arange(scene.A)
        for k,(time,row) in enumerate(zip(times,ids)):
            raw=int(trace["actions"][time,row])
            old=int(primal[k].argmin()//PER_ACTION) if proposal else raw
            i=int(best[k,old])
            alternatives=(raw,) if proposal else range(scene.A)
            for alt in alternatives:
                if alt==old:continue
                j=int(best[k,alt])
                m=float(primal[k,j]-primal[k,i])
                if m<=0:continue
                slope=float(derivative[k,j]-derivative[k,i])
                rows.append((int(time),int(row),states[k].copy(),alt,m,slope,i,j))
    return rows


def protect(scene,net,base,v,d,max_labels=384,branch_repair=False):
    start=time.perf_counter()
    old=scene.rollout(net,base,archive=True)
    rows=candidate_rows(scene,net,base,v,d,old)
    rows.sort(key=lambda r:r[5]/max(r[4],.0001))
    selected=rows[:(max_labels//2 if branch_repair else max_labels)]
    b=scene.labels(net,base,selected) if selected else np.empty(0,bool)
    harmful=[r for r,bad in zip(selected,b)if bad][:192]
    meta=dict(old_success=int(old["success"].sum()),archive_rows=len(rows),labelled=len(selected),
              harmful=int(b.sum()),used=len(harmful))
    if branch_repair:
        # Preview the entire proposed update on development scenes only.
        proposed=scene.rollout(net,params_at(v+d,base),archive=True)
        failed_after=old["success"] & ~proposed["success"]
        proposed["success"]=failed_after
        pivots=candidate_rows(scene,net,base,v,d,proposed,proposal=True)
        pivots.sort(key=lambda r:r[5]/max(r[4],.0001))
        pivots=pivots[:min(96,max_labels//4)]
        # On the proposed history, the old action followed by the old policy
        # must succeed and the proposed action followed by the old policy fail.
        if pivots:
            old_first=[(r[0],r[1],r[2],r[6]//PER_ACTION,*r[4:])for r in pivots]
            new_bad=scene.labels(net,base,pivots)
            old_bad=scene.labels(net,base,old_first)
            positive=[r for r,a,c in zip(pivots,new_bad,old_bad)if a and not c]
        else:
            positive=[]
        # Same maximum number of solver rows as the static correction.
        new_rows=positive[:96]
        harmful=new_rows+harmful[:192-len(new_rows)]
        meta.update(proposal_losses=int(failed_after.sum()),preview_labelled=len(pivots),
                    positive_pivots=len(positive),preview_used=len(new_rows),used=len(harmful))
    if not harmful:
        meta.update(gap=0.,seconds=time.perf_counter()-start,relative_norm=1.)
        return d.clone(),meta
    t,r=np.asarray([x[0]for x in harmful]),np.asarray([x[1]for x in harmful])
    states=torch.tensor(np.stack([x[2]for x in harmful]),dtype=torch.float32)
    pairs=scene.bank[t[:,None],r[:,None],torch.tensor([[x[6],x[7]]for x in harmful])]
    cues=scene.cue[r]
    goals=scene.goal[r]
    def gap(w,s,c,g,a):
        path=balance.path(net,unpack(w,base),s[None,None].expand(1,2,-1),a[None],
                          c[None,None].expand(1,2,-1))
        values=scene.spec.cost(path,g[None])[0]
        return values[1]-values[0]
    matrix=vmap(grad(gap),in_dims=(None,0,0,0,0),chunk_size=48)(v,states,cues,goals,pairs).detach()
    slopes=np.asarray([x[5]for x in harmful])
    error=float(np.max(np.abs((matrix@d).numpy()-slopes)))
    if error>5e-4:
        raise AssertionError(f"Gradient direction mismatch {error}")
    m=np.asarray([x[4]for x in harmful])
    try:
        new,cert=correct(d.numpy(),m,matrix.numpy(),np.ones(len(m)),max(1,meta["old_success"]),
                         .1,keep=.25,floor=.0001,tolerance=1e-8)
        corrected=torch.tensor(new,dtype=d.dtype)
        meta.update(cert,relative_norm=float(corrected.norm()/max(d.norm(),1e-12)),slope_error=error)
    except RuntimeError as exc:
        # The gate may still accept a raw candidate. A failed solver is reported.
        corrected=d.clone()
        meta.update(error=repr(exc),relative_norm=1.)
    meta["seconds"]=time.perf_counter()-start
    return corrected,meta


def select_menu(net,base,v,d,correction,scene,task,anchor):
    if correction is None:
        menu=[("hold",0*d),("raw25",.25*d),("raw50",.5*d),("raw75",.75*d),("raw",d)]
    else:
        menu=[("hold",0*d),("raw50",.5*d),("raw",d),("critical50",.5*correction),("critical",correction)]
    current=scene.task_ids==task
    nold=int(anchor.sum())
    scores=[]
    for name,delta in menu:
        params=params_at(v+delta,base)
        success=scene.rollout(net,params)["success"]
        lost=int((anchor&~success).sum())
        scores.append(dict(name=name,old_loss=lost,new_success=int((success&current).sum()),
                           norm=float(delta.norm()),old_n=nold))
    maximum=scores[0]["old_loss"]+.05*nold
    eligible=[i for i,s in enumerate(scores)if s["old_loss"]<=maximum+1e-9]
    idx=max(eligible,key=lambda i:(scores[i]["new_success"],-scores[i]["old_loss"],-scores[i]["norm"]))
    return menu[idx][1],dict(chosen=menu[idx][0],scores=scores,old_ceiling=maximum)


def verify_task(task):
    rng=np.random.default_rng(175)
    state=task.initial(32,rng,train=True)
    a=task.actions[rng.integers(len(task.actions),size=32)]
    v=task.advance(state,a)
    if task.family=="cartpole":
        # Exact known Gymnasium equation check reused from the repository.
        return reach.verify([task.env],175)
    c=torch.full((32,1),task.cue,dtype=torch.float64)
    torch_result=transition("point",torch.tensor(state),torch.tensor(a@task.rotation.T),c).numpy()
    error=float(np.max(np.abs(v-torch_result)))
    assert error<1e-11
    return error


def seed_trial(family,seed,args):
    tasks=[PhysicalTask(family,i)for i in range(5)]
    try:
        physics_error=max(verify_task(t)for t in tasks)
        root=70_000_033*seed+(100001 if family=="point" else 0)
        torch.manual_seed(seed*631+19)
        net=model_for(family)
        init=dict(net.named_parameters())
        warmup,steps=initial_steps(family),block_steps(family)
        data0=dataset(tasks[0],BATCH*warmup,root+11)
        for k in range(warmup):
            init=step(net,init,data0,k*BATCH,BATCH,LR)
        template={k:x.detach() for k,x in init.items()}
        v=flatten(template)
        current={m:params_at(v,template,True)for m in METHODS}
        reference={m:{} for m in METHODS}
        results=[]
        replay_config={0:slice_data(data0,slice(0,48))}
        test=Scene(tasks,range(5),args.test,root+7001)
        for phase,task in enumerate(PHASES[:args.phases]):
            tick=time.perf_counter()
            seen=sorted(set(PHASES[:phase+1]))
            previous=sorted(set(PHASES[:phase]))
            updates={m:[]for m in METHODS}
            if phase:
                data=dataset(tasks[task],BATCH*steps*BLOCKS,root+1009*phase+11)
                old=cat_data([replay_config[i]for i in previous]) if previous else None
                val=Scene(tasks,seen,args.val,root+1009*phase+301)
                dev=Scene(tasks,previous,args.dev,root+1009*phase+501)
                anchors={}
                for m in ("shrink","critical","repair"):
                    anchor=np.zeros(val.n,bool)
                    for old_task,w in reference[m].items():
                        ids=np.flatnonzero(val.task_ids==old_task)
                        anchor[ids]=val.rollout(net,params_at(w,template),ids)["success"]
                    anchors[m]=anchor
                for block in range(BLOCKS):
                    for m in METHODS:
                        base={k:x.detach()for k,x in current[m].items()}
                        v=flatten(base)
                        d=propose(net,current[m],data,old,root+1009*phase+23+block,
                                  replay=m!="sgd",block=block,steps=steps)
                        extra=dict(raw_norm=float(d.norm()),replay_rows=steps*(BATCH//2 if m!="sgd" else 0))
                        if m in ("shrink","critical","repair"):
                            corrected=None
                            if m in ("critical","repair"):
                                corrected,extra["solver"]=protect(dev,net,base,v,d,branch_repair=m=="repair")
                            delta,extra["gate"]=select_menu(net,base,v,d,corrected,val,task,anchors[m])
                        else:
                            delta=d
                        current[m]=params_at(v+delta,template,True)
                        extra["applied_norm"]=float(delta.norm())
                        updates[m].append(extra)
                if task not in replay_config:
                    replay_config[task]=slice_data(data,slice(0,48))
            metrics={}
            for m,p in current.items():
                if task not in reference[m]:
                    reference[m][task]=flatten(p).detach().clone()
                ids=np.flatnonzero(np.isin(test.task_ids,seen))
                evaluated=test.rollout(net,p,ids,examples=True)
                results_task={}
                for j in seen:
                    ix=test.task_ids[ids]==j
                    results_task[str(j)]={"success":evaluated["success"][ix].astype(int).tolist(),
                                          "example":evaluated["examples"][str(j)]}
                metrics[m]=dict(tasks=results_task,updates=updates[m])
            results.append(dict(phase=phase,task=task,seen=seen,methods=metrics,seconds=time.perf_counter()-tick))
            print(f"{family} {seed} phase {phase} {time.perf_counter()-tick:.1f}s",
                  {m:[sum(row["success"])for row in metrics[m]["tasks"].values()]for m in METHODS},flush=True)
        return dict(seed=seed,family=family,phases=results,physics_error=physics_error,
                    tasks=[dict(id=t.task,cue=t.cue,goal=t.goal.tolist(),name=NAMES[t.task] if family=="point"
                                else f"Gravity/force {t.cue:+.2f}",deadline=t.deadline)for t in tasks])
    finally:
        for t in tasks:t.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family",choices=("cartpole","point"),required=True)
    ap.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    ap.add_argument("--runs",type=Path,default=Path("runs/C12-R3-continual"))
    ap.add_argument("--dev",type=int,default=12)
    ap.add_argument("--val",type=int,default=32)
    ap.add_argument("--test",type=int,default=64)
    ap.add_argument("--phases",type=int,choices=range(1,7),default=6)
    ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    for seed in args.seeds:
        folder=args.runs/f"{args.family}-{seed}"
        cfg=dict(seed=seed,family=args.family,dev=args.dev,val=args.val,test=args.test,
                 phases=PHASES[:args.phases],cues=CUES,width=WIDTH,initial_steps=initial_steps(args.family),
                 blocks=BLOCKS,block_steps=block_steps(args.family),threads=args.threads)
        run_record(folder,cfg,lambda:seed_trial(args.family,seed,args),
                   sources=SOURCE_NAMES+("critical_continual.py",))


if __name__=="__main__":
    main()
