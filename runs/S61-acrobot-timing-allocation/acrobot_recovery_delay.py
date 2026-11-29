"""Test recovery-delay reweighting under Acrobot dynamics changes."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

import acrobot_recovery as base
from cartpole_recovery_delay import SOURCES, allocation_controls, matched_rollin_controls, repair
from run import write_json


@torch.no_grad()
def choices(actor, x, device):
    return actor(torch.as_tensor(x,dtype=torch.float32,device=device)).argmax(-1).cpu().numpy()


def fork_costs(env, state, left, preview, device):
    n = len(state)
    state = np.repeat(state,3,axis=0)
    active = np.ones(len(state),dtype=bool)
    loss = np.zeros(len(state))
    for step in range(1,left+1):
        rows = np.flatnonzero(active)
        if not len(rows):
            break
        previous = state[rows].copy()
        action = rows%3 if step==1 else choices(preview,features,device)
        successor = base.advance(env,previous,action)
        hit = base.height(successor)>1.
        viable = hit.copy()
        if step<left and (~hit).any():
            viable[~hit] = (base.peaks(env,successor[~hit],left-step)>1.).any(-1)
        first_loss = ~viable & (loss[rows]==0.)
        loss[rows[first_loss]] = (left-step+1)/base.HORIZON
        state[rows] = successor
        keep = ~hit
        active[rows[hit]] = False
        features = base.observe(successor[keep],previous[keep],action[keep],left-step)
    if not np.array_equal(loss>0.,active):
        raise RuntimeError("Acrobot fork success contradicts physical viability")
    return np.stack((active,active/base.HORIZON,loss),axis=1).reshape(n,3,3)


def archive(env, rollin, preview, args, seed, *, full=False):
    pools = ([],[])
    counts = [0,0]
    for chunk in range(24):
        state,previous,issued = base.sample(env,2048,seed+1777*chunk)
        feasible = base.peaks(env,state,base.HORIZON)>1.
        size = feasible.sum(-1)
        for i,mask in enumerate(((size>0)&(size<3),size==3)):
            needed = args.memory//2-counts[i]
            rows = np.flatnonzero(mask)[:needed]
            if len(rows):
                pools[i].append(tuple(a[rows] for a in (state,previous,issued,feasible)))
                counts[i] += len(rows)
        if sum(counts)==args.memory:
            break
    if sum(counts)!=args.memory:
        raise RuntimeError(f"Not enough qualified Acrobot roll-in starts: {counts}")
    state,previous,issued,feasible = (np.concatenate(rows) for rows in zip(*pools[0],*pools[1],strict=True))
    inputs, scores = [],[]
    for left in range(base.HORIZON,0,-1):
        if not len(state):
            break
        obs = base.observe(state,previous,issued,left)
        forks = fork_costs(env,state,left,preview,args.device)
        inputs.append(obs)
        scores.append(np.concatenate((~feasible[:,:,None],forks),axis=-1))
        action = choices(rollin,obs,args.device)
        if left>1:
            successor = base.advance(env,state,action)
            unfinished = base.height(successor)<=1.
            if not unfinished.any():
                break
            next_choices = base.peaks(env,successor[unfinished],left-1)>1.
            keep = next_choices.any(-1)
            state,previous,issued = (x[unfinished][keep] for x in (successor,state,action))
            feasible = next_choices[keep]
    observations,costs = np.concatenate(inputs),np.concatenate(scores)
    selected = choices(preview,observations,args.device)
    used = costs[np.arange(len(costs)),selected]
    stronger = used[:,None,-1]>costs[:,:,-1]
    evidence = {"fork_states":len(costs),"terminal_tie":int((stronger & (used[:,None,1]==costs[:,:,1])).any(-1).sum()),
                "immediate_tie":int((stronger & (used[:,None,0]==costs[:,:,0])).any(-1).sum()),
                "mean_oracle_improvement":float((used[:,-1]-costs[:,:,-1].min(-1)).mean())}
    order = np.arange(len(costs)) if full else np.random.default_rng(seed+129).permutation(len(costs))[:args.memory]
    return (torch.as_tensor(observations[order],dtype=torch.float32,device=args.device),
            torch.as_tensor(costs[order],dtype=torch.float32,device=args.device),
            torch.as_tensor(selected[order],device=args.device)),evidence


def trial(args,seed):
    old_env = base.environment(1.,1.)
    new_env = base.environment(1.55,-1.2)
    try:
        error = max(base.verify(e,seed+671) for e in (old_env,new_env))
        old = base.collect(old_env,args,seed+12001)
        new = base.collect(new_env,args,seed+24217)
        enriched = tuple(torch.cat((a,a[old[2]].repeat_interleave(3,dim=0))) for a in old)
        torch.manual_seed(seed)
        reference = nn.Sequential(nn.Linear(old[0].shape[-1],64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,3)).to(args.device)
        base.train(reference,enriched,None,"pretrain",args,seed+97)
        preview = deepcopy(reference)
        base.train(preview,new,None,"pretrain",argparse.Namespace(**{**vars(args),"warmup":args.preview}),seed+593)
        memory,evidence = archive(old_env,preview,preview,args,seed+41521)
        previous,old_evidence = archive(old_env,reference,preview,args,seed+41521,full=args.allocation_study)
        fits = {"frozen":reference,"preview":preview}
        methods = [("ft","ft",memory)]
        objectives = ("distill","terminal_tilt","recovery_time_tilt")
        allocations = {}
        if args.allocation_study:
            methods,allocations = allocation_controls(previous,reference,preview,args,seed+7101)
        elif args.rollin_study:
            for rollin,data in matched_rollin_controls(memory,previous).items():
                methods.extend((f"{rollin}_{m}",m,data) for m in objectives)
        else:
            methods.extend((m,m,memory) for m in (*objectives,"immediate_tilt"))
            methods.append(("reference_rollin","recovery_time_tilt",previous))
        for name,objective,data in methods:
            actor = deepcopy(preview)
            repair(actor,new,data,reference,args,seed+1163,objective)
            fits[name] = actor
        splits = {"old":(old_env,base.sample(old_env,args.trials,seed+150021)),
                  "new":(new_env,base.sample(new_env,args.trials,seed+150031)),
                  "frontier":(old_env,base.frontier_starts(old_env,args.frontier_trials,seed+386033))}
        outcomes = {split:{name:base.evaluate(actor,plant,starts,args,seed+717) for name,actor in fits.items()}
                    for split,(plant,starts) in splits.items()}
        return {"trials":outcomes,"coverage":{"preview":evidence,"reference":old_evidence,"allocations":allocations},"integration_error":error}
    finally:
        old_env.close()
        new_env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--seeds",type=int,nargs="+",default=(3343,3347,3359))
    parser.add_argument("--examples",type=int,default=3200)
    parser.add_argument("--trials",type=int,default=300)
    parser.add_argument("--frontier-trials",type=int,default=128)
    parser.add_argument("--warmup",type=int,default=900)
    parser.add_argument("--preview",type=int,default=250)
    parser.add_argument("--updates",type=int,default=500)
    parser.add_argument("--memory",type=int,default=256)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--batch",type=int,default=48)
    parser.add_argument("--tilt",type=float,default=3.)
    parser.add_argument("--weight",type=float,default=1.)
    parser.add_argument("--rollin-study",action="store_true")
    parser.add_argument("--allocation-study",action="store_true")
    args = parser.parse_args()
    args.observation_noise = 0.
    if not 0<args.preview<args.updates or args.memory<2 or args.memory%2 or not 0<=args.tilt<np.inf:
        parser.error("Ensure a nonnegative finite tilt, a positive even memory, and preview below total updates")
    if args.rollin_study and args.allocation_study:
        parser.error("Choose one matched study per run")
    torch.set_num_threads(2)
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in (*SOURCES,"acrobot_recovery_delay.py","acrobot_recovery.py","actor_recovery_update.py"):
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    plan = "recovery_delay_rollin" if args.rollin_study else "recovery_delay_distillation"
    if args.allocation_study:
        plan = "recovery_timing_allocation"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        part = root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**vars(args),"seed":seed,"deadline":base.HORIZON})
        meta = {"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
                "command":sys.argv,"torch":torch.__version__,"hardware":args.device}
        write_json(part/"metadata.json",meta)
        start = time.perf_counter()
        try:
            row = trial(args,seed)
            write_json(part/"metrics.json",{**row,"seconds":time.perf_counter()-start})
            meta["status"] = "ok"
            print(seed,row["coverage"],{s:{m:sum(v["success"]) for m,v in vals.items()}
                                        for s,vals in row["trials"].items()},flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__ == "__main__":
    main()
