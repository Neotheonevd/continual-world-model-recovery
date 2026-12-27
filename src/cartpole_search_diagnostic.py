"""Explore full-step CEM errors by replacing one score stage or moving the Taylor center."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cartpole_search_critical import (CFG, K, H, SEEDS, SOURCE_NAMES, stage_forks,
    run_record, make_bank, elites, choice, linear_cost, trace_exact, groups,
    confusion, frontier, parts, cartpole, unpack)

METHODS=("fixed","linear_search","exact_first","exact_last","midpoint")


def next_bank(bank,cost,noise):
    _,mu,sd,_=elites(bank,cost,False)
    return make_bank(noise,mu,sd)


def approximate(net,base,v,d,obs,cues,bank,step):
    _,deriv=linear_cost(net,base,v,d,obs,cues,bank)
    return groups(net,base,obs,cues,bank)+step*deriv


def signed_harm_gap(bank,cost,feasible):
    good=feasible.gather(1,(bank[:,:,0,0]>0).long())
    return cost.masked_fill(good,torch.inf).amin(1)-cost.masked_fill(~good,torch.inf).amin(1)


@torch.no_grad()
def diagnostic_chunk(net,base,v,d,obs,cues,feasible,draws):
    i=torch.arange(len(obs))
    b1=make_bank(draws[0])
    old1=groups(net,base,obs,cues,b1)
    old_bank=next_bank(b1,old1,draws[1])
    old2=groups(net,base,obs,cues,old_bank)
    old=choice(old_bank,old2)
    new=unpack(v+d,base)

    # Form old-center search and fixed-pool predictions first.
    p1=approximate(net,base,v,d,obs,cues,b1,1.)
    plin=next_bank(b1,p1,draws[1])
    p2=approximate(net,base,v,d,obs,cues,plin,1.)
    fix=approximate(net,base,v,d,obs,cues,old_bank,1.)

    # At the midpoint we still approximate both CEM rounds; full parameter
    # evaluation is not used by this predictor.
    midv=v+.5*d
    midbase=unpack(midv,base)
    m1=approximate(net,midbase,midv,d,obs,cues,b1,.5)
    mbank=next_bank(b1,m1,draws[1])
    m2=approximate(net,midbase,midv,d,obs,cues,mbank,.5)

    # These two mixed variants intentionally use full costs in a single round.
    # They are diagnostic counterfactuals, not pre-update predictors.
    _,true_bank,true1,true2=trace_exact(net,new,obs,cues,draws)
    final_exact=groups(net,new,obs,cues,plin)
    final_linear=approximate(net,base,v,d,obs,cues,true_bank,1.)

    true_action=choice(true_bank,true2)
    old_ok=feasible[i,old]
    outcomes={"old_ok":old_ok,"truth":~feasible[i,true_action],
              "bank_linear_error":~(plin==true_bank).flatten(1).all(1),
              "bank_mid_error":~(mbank==true_bank).flatten(1).all(1)}
    for name,b,c in (("fixed",old_bank,fix),("linear_search",plin,p2),
                      ("exact_first",true_bank,final_linear),
                      ("exact_last",plin,final_exact),("midpoint",mbank,m2)):
        selected=choice(b,c)
        outcomes[name]=~feasible[i,selected]
        outcomes[name+"_action_error"]=selected!=true_action
        outcomes[name+"_gap"]=signed_harm_gap(b,c,feasible)
    return {k:x.cpu().numpy() for k,x in outcomes.items()}


def trial(net,base,v,d,seed,count):
    cue=CFG["old_regimes"][0]
    env=cartpole.create(cue)
    try:
        scene=90_000_019*seed+63729
        states,possible,enumerated=frontier(env,count,scene)
        draws=torch.randn(2,len(states),K,H,2,generator=torch.Generator().manual_seed(scene+79))
        records=[]
        for sl in parts(len(states),128):
            s=torch.as_tensor(states[sl],dtype=torch.float32)
            c=torch.full((len(s),1),cue)
            labels=torch.as_tensor(possible[sl])
            records.append(diagnostic_chunk(net,base,v,d,s,c,labels,draws[:,sl]))
        data={k:np.concatenate([r[k] for r in records]) for k in records[0]}
        mask=data["old_ok"]
        truth=data["truth"]
        alerts=int((mask&data["fixed"]).sum())
        old_ids=np.flatnonzero(mask)
        result=dict(seed=seed,stage=0,starts=count,frontier=len(states),enumerated=enumerated,
                    old_viable=int(mask.sum()),true_harm=int((mask&truth).sum()),
                    fixed_alert_budget=alerts,
                    bank_linear_error=int((mask&data["bank_linear_error"]).sum()),
                    bank_mid_error=int((mask&data["bank_mid_error"]).sum()),methods={})
        for name in METHODS:
            order=np.argsort(data[name+"_gap"][old_ids],kind="stable")
            matched=np.zeros(len(mask),bool)
            matched[old_ids[order[:alerts]]]=True
            outcome=confusion(data[name],truth,mask)
            result["methods"][name]=dict(**outcome,
                   matched_hits=int((matched&truth).sum()),
                   action_error=int((mask&data[name+"_action_error"]).sum()))
        assert result["methods"]["fixed"]["matched_hits"] == result["methods"]["fixed"]["tp"]
        return result
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs/C12-R2-diagnostic"))
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--starts",type=int,default=8192)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    for seed in args.seeds:
        _,net,base,v,d,_,_=next(stage_forks(seed))
        folder=args.runs/f"cartpole-{seed}-s0"
        result=run_record(folder,dict(seed=seed,starts=args.starts,stage=0,alpha=1.,C12=CFG,
                                      threads=args.threads),
                          lambda:trial(net,base,v,d,seed,args.starts),
                          sources=SOURCE_NAMES+("cartpole_search_diagnostic.py",))
        print(seed,result["true_harm"],{k:[r["tp"],r["fp"],r["fn"],r["matched_hits"]]
                   for k,r in result["methods"].items()},round(result["seconds"],1),flush=True)


if __name__=="__main__":
    main()
