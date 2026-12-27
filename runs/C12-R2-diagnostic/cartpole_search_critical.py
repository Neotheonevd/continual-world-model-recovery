"""Linearize each CEM round on the candidates produced by the predicted search."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import gymnasium
import numpy as np
import torch
from torch.func import jvp

from cartpole_critical import CFG, DEVICE, H, K, groups, parts
from cartpole_critical_frontier import frontier
from propagation import StepModel, batch_data, step
from protection import flatten, unpack
import balance
import cartpole
from run import write_json

SEEDS = tuple(CFG["seeds"])
STAGES = (0, 1, 2)
ALPHAS = (0., 1/16, 1/4, 1.)
POLICIES = ("cem", "stratified")
PREDICTORS = ("two_winners", "fixed_all", "search_linear")
SOURCE_NAMES = ("cartpole_search_critical.py", "cartpole_critical.py", "cartpole_critical_frontier.py",
                "critical_margin.py", "cartpole.py", "balance.py", "audit_reachability.py",
                "visual_data.py", "audit_recovery.py", "visual_pilot.py", "visual_continual.py",
                "continual.py", "protection.py", "propagation.py", "adaptation.py", "run.py")


def stage_forks(seed):
    """The sequential old-domain training and separate update forks in C12."""
    torch.manual_seed(seed * 631 + 19)
    net = StepModel(CFG["width"]).to(DEVICE)
    params = dict(net.named_parameters())
    size, horizon = CFG["batch"], CFG["horizon"]
    for stage, old in enumerate(CFG["old_regimes"]):
        split = seed * 1_000_003 + stage * 1009
        new = CFG["future_regimes"][stage]

        def data(n, branches, cue, offset):
            return cartpole.sample("cartpole", horizon, n, branches, cue, split + offset, DEVICE)

        history = data(size * CFG["train_steps"], 1, old, 11)
        for k in range(CFG["train_steps"]):
            params = step(net, params, history, k*size, size, CFG["lr"])
        novel = data(size * CFG["fork_steps"], 1, new, 167)
        proposal = params
        for k in range(CFG["fork_steps"]):
            proposal = step(net, proposal, novel, k*size, size, CFG["lr"])
        base = {key: value.detach() for key, value in params.items()}
        v = flatten(base)
        d = flatten(proposal).detach() - v
        m = CFG["new_eval_groups"]
        val = batch_data(data(m, 1, new, 211), 0, m)
        test = batch_data(data(m, CFG["branches"], new, 293), 0, m)
        yield stage, net, base, v, d, val, test


def make_bank(noise, mean=None, deviation=None, *, stratified=False):
    n = len(noise)
    g = 2 if stratified else 1
    noise = noise.reshape(n, g, K//g, H, 2)
    if mean is None:
        mean = noise.new_zeros((n,g,1,H,2))
        deviation = torch.full_like(mean,.68)
    a = (mean + deviation*noise).clamp(-1,1)
    a[...,1] = 0
    a[...,0] = torch.where(a[...,0]>=0, 1., -1.)
    if stratified:
        a[:,0,:,0,0] = -1.
        a[:,1,:,0,0] = 1.
    return a.reshape(n,K,H,2)


def elites(bank, value, stratified):
    n = len(bank)
    g = 2 if stratified else 1
    k = 6//g
    costs = value.reshape(n,g,K//g)
    ranked = costs.topk(k+1, largest=False)
    # The minimum boundary gap across the independently searched action groups.
    clearance = (ranked.values[...,k]-ranked.values[...,k-1]).amin(1)
    ix = ranked.indices[...,:k]
    chosen = bank.reshape(n,g,K//g,H,2).gather(
        2, ix[...,None,None].expand(n,g,k,H,2))
    mean = chosen.mean(2,keepdim=True)
    sd = chosen.std(2,keepdim=True).clamp_min(.12)
    return ix, mean, sd, clearance


def choice(bank, values):
    best = values.topk(6,largest=False).indices[:,0]
    return (bank[torch.arange(len(bank)),best,0,0]>0).long()


def final_gap(bank, values):
    selected = choice(bank,values)
    same = (bank[:,:,0,0]>0) == selected[:,None].bool()
    gap = values.masked_fill(same,torch.inf).amin(1)-values.amin(1)
    return gap


def same_elites(a,b):
    return (a.sort(-1).values==b.sort(-1).values).flatten(1).all(1)


@torch.no_grad()
def trace_exact(net, params, obs, cues, draws, stratified=False):
    bank1 = make_bank(draws[0],stratified=stratified)
    costs1 = groups(net, params, obs, cues, bank1)
    ids, mean, sd, _ = elites(bank1,costs1,stratified)
    bank2 = make_bank(draws[1],mean,sd,stratified=stratified)
    costs2 = groups(net,params,obs,cues,bank2)
    return ids,bank2,costs1,costs2


def linear_cost(net, base, v, d, obs, cues, bank):
    return jvp(lambda p:groups(net,unpack(p,base),obs,cues,bank),(v,),(d,))


@torch.no_grad()
def evaluate_policy(net, base, v, d, obs, cues, feasible, draws, stratified):
    i = torch.arange(len(obs))
    b1 = make_bank(draws[0],stratified=stratified)
    c1, dc1 = linear_cost(net,base,v,d,obs,cues,b1)
    # Anchor the archived search to the exact old scores. The JVP returns the
    # same primal to floating-point precision, but avoid changing ties at zero.
    c1_exact = groups(net,base,obs,cues,b1)
    assert torch.allclose(c1,c1_exact,atol=2e-6,rtol=2e-5)
    c1 = c1_exact
    old_elite, mu, sd, _ = elites(b1,c1,stratified)
    b2_old = make_bank(draws[1],mu,sd,stratified=stratified)
    c2, dc2 = linear_cost(net,base,v,d,obs,cues,b2_old)
    c2_exact = groups(net,base,obs,cues,b2_old)
    assert torch.allclose(c2,c2_exact,atol=2e-6,rtol=2e-5)
    c2 = c2_exact
    old_action = choice(b2_old,c2)
    old_ok = feasible[i,old_action]
    if not stratified:
        # Exact integration regression check against the user's planner.
        bank, pick = balance.plan(net,base,obs,cues,None,CFG,cartpole.cost,
                                  discrete=True,draws=draws,return_pool=True)
        assert torch.equal(b2_old,bank)
        assert torch.equal(old_action,(bank[i,pick,0,0]>0).long())

    good = feasible.gather(1,(b2_old[:,:,0,0]>0).long())
    left = c2.masked_fill(~good,torch.inf).argmin(1)
    right = c2.masked_fill(good,torch.inf).argmin(1)
    margin = c2[i,right]-c2[i,left]
    speed = dc2[i,left]-dc2[i,right]
    covered = (~good).any(1) & good.any(1) & (margin>0)
    if stratified:
        assert (good.any(1) & (~good).any(1)).all()
    levels = {}
    for a in ALPHAS:
        # All predictions below only call the reference parameters and JVPs.
        linear1 = c1+a*dc1
        pe, mu, sd, clearance = elites(b1,linear1,stratified)
        pb = make_bank(draws[1],mu,sd,stratified=stratified)
        if torch.equal(pb,b2_old):
            pc, dpc = c2,dc2
        else:
            pc,dpc = linear_cost(net,base,v,d,obs,cues,pb)
            exact_pc = groups(net,base,obs,cues,pb)
            assert torch.allclose(pc,exact_pc,atol=2e-6,rtol=2e-5)
            pc = exact_pc
        linear2 = pc+a*dpc
        predicted = choice(pb,linear2)
        fixed_pred = choice(b2_old,c2+a*dc2)
        two = covered & (margin<a*speed)
        fixed_all = ~feasible[i,fixed_pred]
        search = ~feasible[i,predicted]

        # Exact new-parameter costs are used only for scoring and the
        # post-hoc remainder audit, after predictions have been made.
        new = unpack(v+a*d,base)
        if a==0:
            te,tb,tc1,tc2 = old_elite,b2_old,c1,c2
        else:
            te,tb,tc1,tc2 = trace_exact(net,new,obs,cues,draws,stratified)
        actual = choice(tb,tc2)
        truth = ~feasible[i,actual]
        bank_same = (tb==pb).flatten(1).all(1)
        if torch.equal(tb,pb):
            residual2 = (tc2-linear2).abs().amax(1)
        else:
            test_cost = groups(net,new,obs,cues,pb)
            residual2 = (test_cost-linear2).abs().amax(1)
        residual1 = (tc1-linear1).abs().amax(1)
        certified = (clearance>2*residual1+1e-7) & (final_gap(pb,linear2)>2*residual2+1e-7)
        if torch.any(certified & (predicted!=actual)):
            raise AssertionError("Plan margin condition violated")
        if a==0:
            assert torch.equal(predicted,old_action) and torch.equal(fixed_pred,old_action)

        levels[str(a)] = {name:x.cpu().numpy() for name,x in dict(
            truth=truth, two_winners=two, fixed_all=fixed_all, search_linear=search,
            elite_changed=~same_elites(te,old_elite),
            elite_error=~same_elites(te,pe),
            bank_changed=~(tb==b2_old).flatten(1).all(1), bank_error=~bank_same,
            action_error=predicted!=actual, certified=certified,
            residual1=residual1,residual2=residual2).items()}
    return dict(old_ok=old_ok.cpu().numpy(),covered=covered.cpu().numpy(),levels=levels)


def confusion(pred, truth, mask):
    return dict(tp=int((mask & pred & truth).sum()), fp=int((mask & pred & ~truth).sum()),
                fn=int((mask & ~pred & truth).sum()), tn=int((mask & ~pred & ~truth).sum()))


def analyze_frontier(net, base, v, d, states, possible, cue, seed):
    draws = torch.randn(2,len(states),K,H,2,generator=torch.Generator().manual_seed(seed))
    records = {name:[] for name in POLICIES}
    for sl in parts(len(states),128):
        s = torch.as_tensor(states[sl],dtype=torch.float32)
        c = torch.full((len(s),1),cue)
        feasible = torch.as_tensor(possible[sl])
        for name in POLICIES:
            records[name].append(evaluate_policy(net,base,v,d,s,c,feasible,draws[:,sl],name=="stratified"))

    def join(name):
        chunks = records[name]
        return dict(old_ok=np.concatenate([r["old_ok"] for r in chunks]),
                    covered=np.concatenate([r["covered"] for r in chunks]),
                    levels={str(a):{k:np.concatenate([r["levels"][str(a)][k] for r in chunks])
                        for k in chunks[0]["levels"][str(a)]} for a in ALPHAS})
    together = {name:join(name) for name in POLICIES}
    common = together["cem"]["old_ok"] & together["stratified"]["old_ok"]
    out = {"common_old_viable":int(common.sum())}
    for name, rec in together.items():
        mask, covered = rec["old_ok"],rec["covered"]
        levels = {}
        for a, row in rec["levels"].items():
            truth = row["truth"]
            pred = {p:confusion(row[p],truth,mask) for p in PREDICTORS}
            outside = mask & ~covered
            levels[a] = dict(**pred, actual=int((truth&mask).sum()),
                 common_actual=int((truth&common).sum()), uncovered_actual=int((truth&outside).sum()),
                 uncovered_detected=int((truth&outside&row["search_linear"]).sum()),
                 elite_changed=int((mask&row["elite_changed"]).sum()),
                 elite_error=int((mask&row["elite_error"]).sum()),
                 bank_changed=int((mask&row["bank_changed"]).sum()),
                 bank_error=int((mask&row["bank_error"]).sum()),
                 action_error=int((mask&row["action_error"]).sum()),
                 certified=int((mask&row["certified"]).sum()),
                 residual1_max=float(row["residual1"].max()), residual2_max=float(row["residual2"].max()))
        out[name] = dict(old_viable=int(mask.sum()),covered=int((mask&covered).sum()),levels=levels)
    return out


def run_stage(seed, stage, net, base, v, d, starts):
    rows = []
    visited = CFG["old_regimes"][:stage+1]
    counts = [starts//len(visited)+(i<starts%len(visited)) for i in range(len(visited))]
    for index,(cue,n) in enumerate(zip(visited,counts)):
        env = cartpole.create(cue)
        try:
            scene = 30_000_013*seed + 71003*stage + 7109*index + 7001
            # NumPy accepts larger seeds; torch's generator accepts this range.
            states, possible, n_enum = frontier(env,n,scene)
            if not len(states):
                rows.append(dict(cue=cue,starts=n,frontier=0,enumerated=n_enum))
                continue
            data = analyze_frontier(net,base,v,d,states,possible,cue,scene+79)
            rows.append(dict(cue=cue,starts=n,frontier=len(states),enumerated=n_enum,**data))
        finally:
            env.close()
    return dict(seed=seed,stage=stage,delta_norm=float(d.norm()),regions=rows)


def run_record(folder, config, function, sources=SOURCE_NAMES):
    folder.mkdir(parents=True,exist_ok=False)
    hashes = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in sources}
    meta = dict(command=sys.argv, sources=hashes, status="running", torch=torch.__version__,
                gymnasium=gymnasium.__version__, numpy=np.__version__, hardware="CPU",
                python=platform.python_version(), started=datetime.now(timezone.utc).isoformat())
    write_json(folder/"config.json",config)
    write_json(folder/"metadata.json",meta)
    t = time.perf_counter()
    try:
        result = function()
        result["seconds"] = time.perf_counter()-t
        write_json(folder/"metrics.json",result)
        meta["status"]="ok"
        return result
    except Exception as exc:
        meta.update(status="error",error=repr(exc))
        raise
    finally:
        meta["ended"]=datetime.now(timezone.utc).isoformat()
        write_json(folder/"metadata.json",meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs/C12-R2-search"))
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--stages",nargs="+",type=int,choices=STAGES,default=STAGES)
    p.add_argument("--starts",type=int,default=8192)
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    for seed in args.seeds:
        for stage,net,base,v,d,_,_ in stage_forks(seed):
            if stage not in args.stages:
                continue
            folder = args.runs/f"cartpole-{seed}-s{stage}"
            result=run_record(folder,dict(seed=seed,stage=stage,starts=args.starts,ALPHAS=ALPHAS,
                              C12=CFG,threads=args.threads),lambda:run_stage(seed,stage,net,base,v,d,args.starts))
            print(seed,stage,round(result["seconds"],1),
                  [(r["frontier"],r.get("cem",{}).get("levels",{}).get("1.0",{}).get("actual")) for r in result["regions"]],
                  flush=True)


if __name__=="__main__":
    main()
