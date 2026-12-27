"""Independent fixed-pool local and closed-loop boundary audit on Point."""
import argparse
from pathlib import Path

import numpy as np
import torch

from critical_continual import (PhysicalTask, Scene, candidate_rows, model_for, initial_steps,
                                block_steps, dataset, BATCH, LR, params_at, propose)
from propagation import step
from protection import flatten
from cartpole_search_critical import SOURCE_NAMES, run_record

SEEDS=(811,821,823,827,829,839)
SCALES=(1/16,1/4,1.)
BANDS=(.003,.01,.03)


def fork(seed,tasks):
    torch.manual_seed(seed*631+19)
    model=model_for("point")
    p=dict(model.named_parameters())
    warm=initial_steps("point")
    old=dataset(tasks[0],BATCH*warm,seed*68000003+11)
    for k in range(warm):
        p=step(model,p,old,k*BATCH,BATCH,LR)
    v=flatten(p).detach()
    n=block_steps("point")
    new=dataset(tasks[1],BATCH*n,seed*68000003+31)
    d=propose(model,p,new,None,seed,replay=False,block=0,steps=n)
    base=params_at(v,p)
    return model,base,v,d


def coefficient(scene,model,base,v,d):
    old=scene.rollout(model,base,archive=True)
    archive=candidate_rows(scene,model,base,v,d,old)
    selected=[r for r in archive if r[4]<=max(BANDS) and r[5]<0]
    b=scene.labels(model,base,selected) if selected else np.empty(0,bool)
    n=int(old["success"].sum())
    return dict(n=scene.n,old_success=n,bands={str(e):dict(
        rows=sum(r[4]<=e for r in selected),
        harm=sum(bool(bad) and r[4]<=e for r,bad in zip(selected,b)),
        coefficient=float(sum(-r[5] for r,bad in zip(selected,b)if bad and r[4]<=e)/(max(1,n)*e)))
        for e in BANDS})


def measure(scene,model,base,v,d):
    old=scene.rollout(model,base,archive=True)
    mask=old["success"]
    rows=candidate_rows(scene,model,base,v,d,old)
    lookup={(r[0],r[1],r[3]):r for r in rows}
    needed={}
    predictions={}
    actual={}
    for alpha in SCALES:
        predicted=[r for r in rows if r[4]+alpha*r[5]<0]
        predictions[alpha]=predicted
        for r in predicted:needed[(r[0],r[1],r[3])]=r
        new=scene.rollout(model,params_at(v+alpha*d,base),archive=True)
        first={}
        for i in np.flatnonzero(mask):
            common=(old["actions"][:,i]>=0)&(new["actions"][:,i]>=0)
            changed=np.flatnonzero(common&(old["actions"][:,i]!=new["actions"][:,i]))
            if len(changed):
                t=int(changed[0])
                a=int(new["actions"][t,i])
                key=(t,int(i),a)
                first[int(i)]=key
                needed[key]=lookup.get(key,(t,int(i),old["states"][t,i],a))
            elif not new["success"][i]:
                raise AssertionError("No action difference but different outcome")
        actual[alpha]=(new["success"],first)
    keys=list(needed)
    labels=scene.labels(model,base,[needed[k]for k in keys]) if keys else np.empty(0,bool)
    b=dict(zip(keys,labels))
    levels={}
    for a,pr in predictions.items():
        new,first=actual[a]
        bad=mask&~new
        single=np.zeros(scene.n,bool)
        for i,key in first.items():single[i]=b[key]
        pred_first={}
        for t,i,s,j,m,dm,left,right in pr:
            key=(t,i,j)
            oldpred=pred_first.get(i)
            if oldpred is None or (t,m+a*dm)<(oldpred[0],oldpred[1]):
                pred_first[i]=(t,m+a*dm,key)
        hits=sum(pred_first[i][2]==j for i,j in first.items() if i in pred_first)
        repairs=int((single&~bad).sum())
        later=int((~single&bad).sum())
        assert int(bad.sum())==int(single.sum())-repairs+later
        levels[str(a)]=dict(failed=int(bad.sum()),S=int(sum(b[(r[0],r[1],r[3])]for r in pr)),
                            switched=len(first),linear_first=len(pred_first),first_exact=int(hits),
                            single=int(single.sum()),repairs=repairs,later= later,mismatch=repairs+later,
                            predicted_rows=len(pr),labelled=len(keys))
    return dict(n=scene.n,old_success=int(mask.sum()),archive_rows=len(rows),levels=levels)


def trial(seed,n):
    tasks=[PhysicalTask("point",i)for i in range(5)]
    try:
        model,base,v,d=fork(seed,tasks)
        fit=Scene(tasks,[0],n//2,seed*73000001+12)
        test=Scene(tasks,[0],n,seed*73000001+33)
        c=coefficient(fit,model,base,v,d)
        out=measure(test,model,base,v,d)
        return dict(seed=seed,delta_norm=float(d.norm()),coefficient=c,test=out)
    finally:
        for t in tasks:t.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,default=Path("runs/C12-R3-point-theory"))
    ap.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    ap.add_argument("--test",type=int,default=128)
    ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    for seed in args.seeds:
        r=run_record(args.runs/f"point-{seed}",dict(seed=seed,test=args.test,bands=BANDS,scales=SCALES,
                     threads=args.threads),lambda:trial(seed,args.test),
                     sources=SOURCE_NAMES+("critical_continual.py","critical_point_theory.py"))
        print(seed,r["test"]["old_success"],r["test"]["levels"],round(r["seconds"],1),flush=True)


if __name__=="__main__":
    main()
