"""Cumulative task-balanced selection with old protection and new-task action repair."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import grad, vmap
from scipy.optimize import minimize

from critical_continual import (PhysicalTask, Scene, PHASES, NAMES, PER_ACTION, LR, BATCH, WIDTH,
    model_for, initial_steps, block_steps, BLOCKS, dataset, candidate_rows, protect,
    params_at, cat_data, slice_data, propose)
from cartpole_critical import balance, prediction_mse
from cartpole_search_critical import SOURCE_NAMES,run_record
from propagation import batch_data,step
from protection import flatten,unpack

SEEDS=(751,757,761,769,773,787)
METHODS=("replay","balanced_shrink","balanced_old","balanced_signed")


def row_gradients(scene,net,base,v,rows):
    states=torch.tensor(np.stack([r[2]for r in rows]),dtype=torch.float32)
    times,ids=np.asarray([r[0]for r in rows]),np.asarray([r[1]for r in rows])
    pairs=scene.bank[times[:,None],ids[:,None],torch.tensor([[r[6],r[7]]for r in rows])]
    cues,goals=scene.cue[ids],scene.goal[ids]
    def gap(w,s,c,g,a):
        path=balance.path(net,unpack(w,base),s[None,None].expand(1,2,-1),a[None],
                          c[None,None].expand(1,2,-1))
        costs=scene.spec.cost(path,g[None])[0]
        return costs[1]-costs[0]
    return vmap(grad(gap),in_dims=(None,0,0,0,0),chunk_size=48)(v,states,cues,goals,pairs).detach().numpy()


def signed_prox(d,a,b,cap,tol=1e-7):
    """Minimize 1/2||x-d||² + sum cap[-b-Ax]_+, subject to ||x||<=||d||.

    The negative dual has gradient b+A proj_ball(d+A^T z), 0<=z<=cap.
    """
    d=np.asarray(d,np.float64)
    a,b,cap=map(lambda x:np.asarray(x,np.float64),(a,b,cap))
    if not len(b):
        return d.copy(),dict(gap=0.,objective=0.,rows=0)
    radius=np.linalg.norm(d)
    if radius==0:
        return d.copy(),dict(gap=0.,objective=float(cap@np.maximum(-b,0.)),rows=len(b))
    d2=d@d
    def recover(z):
        y=d+a.T@z
        norm=np.linalg.norm(y)
        x=y*min(1.,radius/max(norm,1e-300))
        return x,y
    def objective(z):
        x,y=recover(z)
        s=x-y
        val=b@z+.5*(y@y-s@s-d2)
        return float(val), b+a@x
    def metrics(z):
        x,_=recover(z)
        delta=x-d
        P=.5*(delta@delta)+cap@np.maximum(-b-a@x,0.)
        D,_=objective(z)
        return x,float(max(0.,P+D)),float(P)
    bounds=list(zip(np.zeros_like(cap),cap))
    opt=minimize(objective,np.zeros(len(b)),jac=True,method="L-BFGS-B",bounds=bounds,
                 options=dict(ftol=1e-15,gtol=1e-12,maxiter=3000,maxls=80,maxcor=50))
    z=np.clip(opt.x,0.,cap)
    x,gap,value=metrics(z)
    if gap>tol and len(b)<=192:
        opt2=minimize(objective,z,jac=True,method="SLSQP",bounds=bounds,
                      options=dict(ftol=1e-12,maxiter=1000))
        q=np.clip(opt2.x,0.,cap)
        alt=metrics(q)
        if alt[1]<gap:x,gap,value=alt
    initial=.0+cap@np.maximum(-b-a@d,0.)
    if value>initial+1e-8 or gap>max(tol,1e-6):
        return d.copy(),dict(gap=gap,objective=value,raw_objective=float(initial),rows=len(b),
                             rejected=True)
    return x,dict(gap=gap,objective=value,raw_objective=float(initial),rows=len(b),
                  rejected=False)


def diverse_small_margins(rows,limit):
    """Cycle through candidate ranks within each failing episode."""
    groups={}
    for row in sorted(rows,key=lambda r:r[4]):
        groups.setdefault(row[1],[]).append(row)
    out=[]
    rank=0
    while len(out)<limit:
        active=[seq[rank]for seq in groups.values()if rank<len(seq)]
        if not active:break
        active.sort(key=lambda r:r[4])
        out.extend(active[:limit-len(out)])
        rank+=1
    return out


def signed_update(old_scene,new_scene,net,base,v,d):
    started=time.perf_counter()
    old=old_scene.rollout(net,base,archive=True)
    old_rows=candidate_rows(old_scene,net,base,v,d,old)
    old_rows.sort(key=lambda r:r[5]/max(r[4],.0001))
    old_rows=old_rows[:192]
    bad=old_scene.labels(net,base,old_rows)if old_rows else np.empty(0,bool)
    old_good=[r for r,b in zip(old_rows,bad)if b]

    raw=v+d
    proposal=params_at(raw,base)
    new=new_scene.rollout(net,proposal,archive=True)
    failed=~new["success"]
    new["success"]=failed
    new_rows=candidate_rows(new_scene,net,proposal,raw,d,new)
    new_rows=diverse_small_margins(new_rows,192)
    new_bad=new_scene.labels(net,proposal,new_rows)if new_rows else np.empty(0,bool)
    new_good=[r for r,b in zip(new_rows,new_bad)if not b]

    old_take=min(96,len(old_good))
    new_take=min(96,len(new_good))
    extra=192-old_take-new_take
    old_take+=min(extra,len(old_good)-old_take)
    new_take+=min(192-old_take-new_take,len(new_good)-new_take)
    old_good=old_good[:old_take]
    new_good=new_good[:new_take]
    aa,bb,cc=[],[],[]
    dv=d.numpy().astype(np.float64)
    def rows_to_hinge(scene,p,vector,rows,new_side,n):
        if not rows:return
        g=row_gradients(scene,net,p,vector,rows).astype(np.float64)
        m=np.asarray([r[4]for r in rows])
        L=np.linalg.norm(g,axis=1)
        use=L>1e-12
        g,m,L=g[use],m[use],L[use]
        # For new repair rows, flip the old positive margin at the proposal center:
        # m + g^T (x-d) <= -kappa*m.
        a=-g/L[:,None] if new_side else g/L[:,None]
        b=(-(1+.25)*m+g@dv)/L if new_side else (1-.25)*m/L
        cap=(.1/max(1,n))*L/(.25*np.maximum(m,.0001))
        aa.append(a)
        bb.append(b)
        cc.append(cap)
    rows_to_hinge(old_scene,base,v,old_good,False,int(old["success"].sum()))
    rows_to_hinge(new_scene,proposal,raw,new_good,True,new_scene.n)
    if aa:
        x,meta=signed_prox(dv,np.concatenate(aa),np.concatenate(bb),np.concatenate(cc))
    else:
        x,meta=dv.copy(),dict(gap=0.,rows=0,rejected=False)
    x=torch.tensor(x,dtype=d.dtype)
    meta.update(old_labels=len(old_rows),new_labels=len(new_rows),old_selected=len(old_good),
                new_selected=len(new_good),new_proposal_failures=int(failed.sum()),old_success=int(old["success"].sum()),
                norm=float(x.norm()),seconds=time.perf_counter()-started)
    assert x.norm()<=d.norm()+1e-5
    return x,meta


def choose_balanced(net,base,v,d,x,scene,valid,current):
    if x is None:
        menu=[("hold",0*d),("raw25",.25*d),("raw50",.5*d),("raw75",.75*d),("raw",d)]
    else:
        menu=[("hold",0*d),("raw50",.5*d),("raw",d),("corrected50",.5*x),("corrected",x)]
    candidates=[]
    for name,u in menu:
        params=params_at(v+u,base)
        success=scene.rollout(net,params)["success"]
        scores=[float(success[scene.task_ids==j].mean())for j in scene.which]
        merit=(2*np.mean(scores)+min(scores))/3.
        mse=prediction_mse(net,params,valid)
        candidates.append(dict(name=name,task_success=scores,merit=float(merit),mse=mse,
                               norm=float(u.norm())))
    idx=max(range(len(menu)),key=lambda i:(candidates[i]["merit"],-candidates[i]["mse"],-candidates[i]["norm"]))
    return menu[idx][1],dict(chosen=menu[idx][0],scores=candidates,task_order=scene.which.tolist())


def trial(family,seed,args,folder):
    tasks=[PhysicalTask(family,i)for i in range(5)]
    root=170000033*seed+(100001 if family=="point" else 0)
    try:
        torch.manual_seed(seed*631+19)
        net=model_for(family)
        init=dict(net.named_parameters())
        warm=initial_steps(family)
        steps=block_steps(family)
        data0=dataset(tasks[0],BATCH*warm,root+11)
        for k in range(warm):
            init=step(net,init,data0,k*BATCH,BATCH,LR)
        template={k:p.detach()for k,p in init.items()}
        v=flatten(template)
        current={m:params_at(v,template,True)for m in METHODS}
        memories={0:slice_data(data0,slice(0,48))}
        test=Scene(tasks,range(5),args.test,root+7001)
        phases=[]
        for phase,task in enumerate(PHASES[:args.phases]):
            tm=time.perf_counter()
            seen=sorted(set(PHASES[:phase+1]))
            previous=sorted(set(PHASES[:phase]))
            updates={m:[]for m in METHODS}
            if phase:
                data=dataset(tasks[task],BATCH*steps*BLOCKS,root+1009*phase+11)
                old_memory=cat_data([memories[j]for j in previous])
                valid_data=dataset(tasks[task],192,root+1009*phase+29)
                valid=batch_data(valid_data,0,192)
                val=Scene(tasks,seen,args.val,root+1009*phase+301)
                dev=Scene(tasks,previous,args.dev,root+1009*phase+501)
                new_dev=Scene(tasks,[task],args.val,root+1009*phase+601)
                for block in range(BLOCKS):
                    for method in METHODS:
                        p=current[method]
                        base={k:x.detach()for k,x in p.items()}
                        v=flatten(base)
                        d=propose(net,p,data,old_memory,root+1009*phase+23+block,
                                  replay=True,block=block,steps=steps)
                        info=dict(raw_norm=float(d.norm()))
                        if method=="replay":
                            u=d
                        else:
                            x=None
                            if method=="balanced_old":x,info["solver"]=protect(dev,net,base,v,d)
                            if method=="balanced_signed":x,info["solver"]=signed_update(dev,new_dev,net,base,v,d)
                            u,info["gate"]=choose_balanced(net,base,v,d,x,val,valid,task)
                        current[method]=params_at(v+u,template,True)
                        info["applied_norm"]=float(u.norm())
                        updates[method].append(info)
                if task not in memories:memories[task]=slice_data(data,slice(0,48))
            results={}
            for method,p in current.items():
                ids=np.flatnonzero(np.isin(test.task_ids,seen))
                outcome=test.rollout(net,p,ids,examples=True)
                results[method]=dict(tasks={str(j):dict(
                    success=outcome["success"][test.task_ids[ids]==j].astype(int).tolist(),
                    example=outcome["examples"][str(j)])for j in seen},updates=updates[method])
            phases.append(dict(phase=phase,task=task,seen=seen,methods=results,seconds=time.perf_counter()-tm))
            print(family,seed,phase,round(time.perf_counter()-tm,1),
                  {m:[sum(r["success"])for r in results[m]["tasks"].values()]for m in METHODS},flush=True)
        # Save the actual final shared parameters for live execution on new scenes.
        checkpoint={m:{k:x.detach().cpu()for k,x in p.items()}for m,p in current.items()}
        torch.save(checkpoint,folder/"final_models.pt")
        return dict(seed=seed,family=family,phases=phases,checkpoint="final_models.pt",
                    tasks=[dict(id=t.task,cue=t.cue,goal=t.goal.tolist(),name=NAMES[t.task]if family=="point"
                                else f"Gravity/force {t.cue:+.2f}",deadline=t.deadline)for t in tasks])
    finally:
        for t in tasks:t.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family",choices=("point","cartpole"),required=True)
    ap.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    ap.add_argument("--runs",type=Path,default=Path("runs/C12-R4-signed"))
    ap.add_argument("--dev",type=int,default=12)
    ap.add_argument("--val",type=int,default=32)
    ap.add_argument("--test",type=int,default=64)
    ap.add_argument("--phases",type=int,choices=range(1,7),default=6)
    ap.add_argument("--threads",type=int,default=1)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    for seed in args.seeds:
        folder=args.runs/f"{args.family}-{seed}"
        run_record(folder,dict(seed=seed,family=args.family,dev=args.dev,val=args.val,test=args.test,
                   phases=PHASES[:args.phases],methods=METHODS,threads=args.threads,
                   initial_steps=initial_steps(args.family),block_steps=block_steps(args.family)),
                   lambda:trial(args.family,seed,args,folder),
                   sources=SOURCE_NAMES+("critical_continual.py","critical_signed_continual.py"))


if __name__=="__main__":
    main()
