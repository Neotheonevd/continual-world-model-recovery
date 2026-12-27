"""Confirm the recovery-weighted update on the two later C12 adaptation forks."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import functional_call

from cartpole_critical import (CFG, T, H, K, DEVICE, Cohort, gradients, prediction_mse,
                              reach, cartpole, balance)
from cartpole_search_critical import (SEEDS, SOURCE_NAMES, stage_forks, run_record)
from critical_margin import correct
from protection import unpack

METHODS = ("hold","full","critical","scale_mse","all_actions","viability")


class RegimeCohort(Cohort):
    """C12 cohort with an arbitrary physical cue, including zero old successes."""
    def __init__(self,net,base,env,cue,count,seed,archive=True):
        self.net,self.base,self.env = net,base,env
        self.n = count
        self.init = cartpole.initial(count,np.random.default_rng(seed))
        self.cue = torch.full((count,1),float(cue))
        self.draws = torch.randn(T,CFG["mpc_iterations"],count,K,H,2,
                                 generator=torch.Generator().manual_seed(seed+401))
        self.bank = torch.empty((T,count,K,H,2)) if archive else None
        self.states = np.empty((T,count,4))
        self.act = np.empty((T,count),dtype=np.int64)
        self.left = torch.empty((T,count),dtype=torch.long)
        self.ok = self.reference()
        self.ids = np.flatnonzero(self.ok)


def build_rows(cohorts,v,d):
    archive = []
    for j,co in enumerate(cohorts):
        co.margins(v,d)
        mask = np.isfinite(co.m)
        labels = co.labels(mask,False)
        t,r = np.where(mask)
        archive.extend((j,int(a),int(b),float(co.m[a,b]),float(co.dm[a,b]),bool(labels[a,b]))
                       for a,b in zip(t,r))
    return archive


def correction(cohorts,rows,v,d,cap,strength,floor,harm):
    take = [r for r in rows if r[-1] or not harm]
    take.sort(key=lambda r:r[4]/r[3])
    chosen = take[:cap]
    gs,ms = [],[]
    err = 0.
    for j,co in enumerate(cohorts):
        subset = [r for r in chosen if r[0]==j]
        if not subset:
            continue
        t,r = [np.asarray([u[k] for u in subset],dtype=int) for k in (1,2)]
        pairs = co.pairs(t,r)
        g = gradients(co.net,co.base,v,*pairs)
        err = max(err,float(np.max(np.abs((g @ d).numpy()-co.dm[t,r]))))
        gs.append(g.numpy())
        ms.append(co.m[t,r])
    if err>5e-4:
        raise AssertionError(f"JVP disagreement {err}")
    n = sum(len(co.ids) for co in cohorts)
    if not gs:
        return d.clone(),dict(rows=0,gap=0.,harmful_selected=0,slope_error=err)
    m,g = np.concatenate(ms),np.concatenate(gs)
    x,cert = correct(d.numpy(),m,g,np.ones(len(m)),n,strength,keep=.25,
                     floor=floor,tolerance=1e-8)
    x = torch.as_tensor(x,dtype=d.dtype)
    if x.norm()>d.norm()+1e-5:
        raise AssertionError("Correction increased the proposed norm")
    cert.update(harmful_selected=sum(r[-1] for r in chosen), selected=len(chosen),
                slope_error=err,relative_norm=float(x.norm()/max(d.norm(),1e-12)))
    return x,cert


def viability(net,base,v,d,val,seed,stage,visited):
    x,a,c,target = val
    full = (v+d).requires_grad_()
    loss = (functional_call(net,unpack(full,base),(x,a,c))-target).square().mean()
    gradient = torch.autograd.grad(loss,full)[0].detach()
    gain = max(0.,prediction_mse(net,base,val)-float(loss.detach()))
    adaptation = -gradient,-gradient.dot(d)-CFG["adaptation_tolerance"]*gain
    split = seed*1_000_003+stage*1009
    items = [cartpole.sample("cartpole",CFG["horizon"],CFG["anchor_size"],CFG["branches"],
                             cue,split+23+13*j,DEVICE) for j,cue in enumerate(visited)]
    support = tuple(torch.cat(part) for part in zip(*items))
    return balance.select_and_project(net,base,d,support,adaptation,CFG,"viability",
                                      risk_fn=cartpole.risk,cost_fn=cartpole.cost)[0]


def tally(co,params):
    first,lost,gained = co.rollout(params,all_starts=True)
    n = co.n
    n_old = int(co.ok.sum())
    return dict(n=n,old_success=n_old,lost=int(lost.sum()),gained=gained,
                success=n_old-int(lost.sum())+gained,switched=int(((first<T)&co.ok).sum()))


def stage_trial(seed,stage,net,base,v,d,val,test,args):
    visited = CFG["old_regimes"][:stage+1]
    new = CFG["future_regimes"][stage]
    envs = []
    def cohort(cue,count,split,index,archive):
        env = cartpole.create(cue)
        envs.append(env)
        scene = 50_000_017*seed + 81013*stage + 7109*index + split
        return RegimeCohort(net,base,env,cue,count,scene,archive)
    t0 = time.perf_counter()
    try:
        fit = [cohort(cue,args.train//len(visited),1001,i,True) for i,cue in enumerate(visited)]
        fit_rows = build_rows(fit,v,d)
        harmful=sum(r[-1] for r in fit_rows)
        if not sum(len(co.ids) for co in fit):
            raise RuntimeError("No surviving reference episodes in development data")
        cap = min(args.max_rows,harmful)
        critic,cert = correction(fit,fit_rows,v,d,cap,args.strength,args.floor,True)
        all_actions,acert = correction(fit,fit_rows,v,d,cap,args.strength,args.floor,False)
        n_fit=sum(co.n for co in fit)
        fit_ok=sum(len(co.ids) for co in fit)
        fit_stats=dict(n=n_fit,old_success=fit_ok,rows=len(fit_rows),harmful=harmful,
                       missing=sum(co.missing for co in fit),ties=sum(co.ties for co in fit))
        del fit,fit_rows
        def mse(z,data):
            return prediction_mse(net,unpack(v+z,base),data)
        scale = np.linspace(0,1,41)
        target = mse(critic,val)
        ratio = float(scale[np.argmin([abs(mse(d*a,val)-target) for a in scale])])
        vectors = dict(hold=torch.zeros_like(d),full=d,critical=critic,scale_mse=ratio*d,
                       all_actions=all_actions,viability=viability(net,base,v,d,val,seed,stage,visited))
        fit_seconds = time.perf_counter()-t0
        held = [cohort(cue,args.test//len(visited),2001,i,False) for i,cue in enumerate(visited)]
        new_co = cohort(new,args.new_test,3001,len(visited),False)
        outputs = {}
        for name,z in vectors.items():
            t = time.perf_counter()
            p = unpack(v+z,base)
            old = [dict(cue=cue,**tally(co,p)) for cue,co in zip(visited,held)]
            future = tally(new_co,p)
            outputs[name] = dict(old=old,new=future,new_mse=mse(z,test),val_mse=mse(z,val),
                                 norm=float(z.norm()),test_seconds=time.perf_counter()-t)
        for name,record in outputs.items():
            for row in record["old"]+ [record["new"]]:
                assert row["success"]==row["old_success"]-row["lost"]+row["gained"]
                if name=="hold":
                    assert not row["lost"] and not row["gained"] and not row["switched"]
        return dict(seed=seed,stage=stage,fit=fit_stats,delta_norm=float(d.norm()),
                    matched_scale=ratio,solver=cert,all_solver=acert,methods=outputs,
                    fit_seconds=fit_seconds)
    finally:
        for env in envs:
            env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,default=Path("runs/C12-R2-stages"))
    ap.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    ap.add_argument("--stages",nargs="+",type=int,choices=(0,1,2),default=(1,2))
    ap.add_argument("--train",type=int,default=144)
    ap.add_argument("--test",type=int,default=288)
    ap.add_argument("--new-test",type=int,default=144)
    ap.add_argument("--strength",type=float,default=.1)
    ap.add_argument("--floor",type=float,default=.0001)
    ap.add_argument("--max-rows",type=int,default=192)
    ap.add_argument("--threads",type=int,default=2)
    args = ap.parse_args()
    if min(args.train,args.test,args.new_test,args.max_rows,args.threads)<=0:
        ap.error("All counts must be positive")
    torch.set_num_threads(args.threads)
    for seed in args.seeds:
        for stage,net,base,v,d,val,test in stage_forks(seed):
            if stage not in args.stages:
                continue
            folder = args.runs/f"cartpole-{seed}-s{stage}"
            config = dict(seed=seed,stage=stage,C12=CFG,**{k:v for k,v in vars(args).items()
                                                        if k not in ("runs","seeds","stages")})
            r = run_record(folder,config,lambda:stage_trial(seed,stage,net,base,v,d,val,test,args),
                           sources=SOURCE_NAMES+("cartpole_critical_stages.py",))
            print(seed,stage,round(r["seconds"],1),
                  {k:[sum(t["lost"] for t in row["old"]),row["new"]["success"]] for k,row in r["methods"].items()},
                  flush=True)


if __name__=="__main__":
    main()
