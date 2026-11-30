"""Run matched exact-control adaptations on the complete frozen v1 scenarios."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import acrobot_recovery as acro
from build_benchmark_v1 import choices, state_plant, state_settings
import cartpole_set_distillation as cart
from cartpole_recovery_delay import SOURCES, allocation_controls, repair
from run import write_json


def stepping(task,env,q,a):
    if task=="cartpole":
        state = cart.reach.advance(env,q,cart.FORCES[a])
        return state,cart.vd.failed("cartpole",state)
    state = acro.advance(env,q,a)
    return state,acro.height(state)>1.


def observed(task,q,previous,issued,left):
    if task=="cartpole":
        return np.column_stack((cart.inputs(q,left),(q-previous)/np.array([2.4,.21,1.,1.]),issued/4.))
    return acro.observe(q,previous,issued,left)


@torch.no_grad()
def predicted(actor,x,device):
    return actor(torch.as_tensor(x,device=device,dtype=torch.float32)).argmax(-1).cpu().numpy()


def expert(task,env,q,left):
    if task=="cartpole":
        viable,margin,_ = cart.bounds(env,q,left)
        return viable,margin.argmax(-1)
    score = acro.peaks(env,q,left)
    return score>1.,score.argmax(-1)


def teaching(task,env,starts,horizons,device):
    neutral = 2 if task=="cartpole" else 1
    q,terminated = stepping(task,env,starts,np.full(len(starts),neutral))
    rows = []
    for deadline in horizons:
        allowed,target = expert(task,env,q,deadline-1)
        keep = ~terminated & allowed.any(-1)
        x = observed(task,q,starts,np.full(len(q),neutral),deadline-1)
        rows.append((x[keep],target[keep]))
    return tuple(torch.as_tensor(np.concatenate(v),dtype=d,device=device)
                 for d,v in zip((torch.float32,torch.long),zip(*rows),strict=True))


def single_forks(task,env,q,left,preview,device):
    k = 5 if task=="cartpole" else 3
    n = len(q)
    q = np.repeat(q,k,axis=0)
    alive = np.ones(len(q),dtype=bool)
    closure = np.zeros(len(q))
    killed = np.zeros(len(q))
    first = np.zeros(len(q),dtype=bool)
    for offset in range(1,left+1):
        rows = np.flatnonzero(alive)
        if not len(rows):
            break
        action = rows%k if offset==1 else predicted(preview,x,device)
        next_q,terminal = stepping(task,env,q[rows],action)
        viable = terminal.copy() if task=="acrobot" else ~terminal
        if offset<left:
            check = ~terminal
            if check.any():
                viable[check] = choices(task,env,next_q[check],left-offset).any(-1)
        elif task=="acrobot":
            viable = terminal
        delay = (left-offset+1)/left
        loss = ~viable & (closure[rows]==0)
        closure[rows[loss]] = delay
        if offset==1:
            first[rows] = ~viable
        if task=="cartpole":
            killed[rows[terminal]] = delay
        x = observed(task,next_q[~terminal],q[rows][~terminal],action[~terminal],left-offset)
        q[rows] = next_q
        alive[rows[terminal]] = False
    failure = ~alive if task=="cartpole" else alive
    if not np.array_equal(failure,closure>0):
        raise RuntimeError("Exact branch timing disagrees with final outcome")
    return np.stack((first,failure,killed,closure),axis=-1).reshape(n,k,4)


def archive(task,env,starts,horizons,actor,preview,device):
    neutral = 2 if task=="cartpole" else 1
    initial,ended = stepping(task,env,starts,np.full(len(starts),neutral))
    pools = []
    for deadline in horizons:
        q,previous,issued = initial[~ended],starts[~ended],np.full(int((~ended).sum()),neutral)
        for left in range(deadline-1,0,-1):
            if not len(q):
                break
            viable = choices(task,env,q,left).any(-1)
            q,previous,issued = (v[viable] for v in (q,previous,issued))
            if not len(q):
                break
            x = observed(task,q,previous,issued,left)
            plan = predicted(actor,x,device)
            scores = single_forks(task,env,q,left,preview,device)
            pools.append((x,scores,predicted(preview,x,device)))
            next_q,terminal = stepping(task,env,q,plan)
            q,previous,issued = next_q[~terminal],q[~terminal],plan[~terminal]
    union = tuple(np.concatenate(v) for v in zip(*pools,strict=True))
    ids = np.unique(union[0],axis=0,return_index=True)[1]
    return tuple(torch.as_tensor(v[ids],dtype=d,device=device)
                 for d,v in zip((torch.float32,torch.float32,torch.long),union,strict=True))


def simulate(task,env,actor,starts,original_witness,deadline,device,uniforms=None):
    k = 2 if task=="cartpole" else 1
    prev = starts.copy()
    issued = np.full(len(starts),k)
    q,done = stepping(task,env,prev,issued)
    success = np.zeros(len(starts),dtype=bool) if task=="cartpole" else done.copy()
    active = ~done
    lost = np.full(len(starts),-1,dtype=int)
    feasible = np.zeros(len(starts),dtype=bool)
    if active.any():
        feasible[active] = choices(task,env,q[active],deadline-1).any(-1)
    if task=="acrobot":
        feasible |= success
    lost[original_witness&~feasible] = 1
    for stamp in range(2,deadline+1):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        x = observed(task,q[ids],prev[ids],issued[ids],deadline-stamp+1)
        if uniforms is None:
            action = predicted(actor,x,device)
        else:
            with torch.no_grad():
                probabilities = actor(torch.as_tensor(x, dtype=torch.float32, device=device)).softmax(-1)
                cdf = probabilities.cumsum(-1).cpu().numpy()
            action = (uniforms[ids, stamp - 1, None] > cdf[:, :-1]).sum(-1)
        previous = q[ids].copy()
        result,stop = stepping(task,env,previous,action)
        prev[ids],q[ids],issued[ids] = previous,result,action
        if task=="acrobot":
            success[ids[stop]] = True
        active[ids[stop]] = False
        left = deadline-stamp
        can = stop.copy() if task=="acrobot" else ~stop
        if left and (~stop).any():
            can[~stop] = choices(task,env,result[~stop],left).any(-1)
        elif task=="acrobot":
            can = stop
        close = ~can & (lost[ids]<0) & original_witness[ids]
        lost[ids[close]] = stamp
    if task=="cartpole":
        success = active
    if (success&(lost>0)).any() or (success&~original_witness).any():
        raise RuntimeError("Physical exact data contradicted execution")
    return {"success":success.astype(int).tolist(),"first_irreversible":lost.tolist(),
            "feasible_after_probe":feasible.astype(int).tolist()}


@torch.no_grad()
def decision_audit(pool,fits,tilt):
    obs,costs,_ = pool
    terminal,timing = costs[:,:,1],costs[:,:,3]
    same_terminal = terminal[:,:,None]==terminal[:,None,:]
    separated = (same_terminal & (timing[:,:,None]!=timing[:,None,:])).any(dim=(1,2))
    prior = fits["frozen"](obs)
    target_end = (prior-tilt*terminal).argmax(-1)
    target_time = (prior-tilt*timing).argmax(-1)
    result = {"fork_states":len(obs),"same_terminal_timing_separation":int(separated.sum()),
              "tilted_teacher_action_changes":int((target_end!=target_time).sum()),"matched":{}}
    pairs = [("tilt","timing_terminal_tilt","timing_recovery_time_tilt"),
             ("margin","timing_terminal_margin","timing_recovery_time_margin")]
    if "timing_conditional_recovery_tilt" in fits:
        pairs.append(("conditional","timing_terminal_tilt","timing_conditional_recovery_tilt"))
    for name,end,time in pairs:
        a,b = (fits[key](obs).argmax(-1)[:,None] for key in (end,time))
        delta = timing.gather(1,b).squeeze(1)-timing.gather(1,a).squeeze(1)
        end_delta = terminal.gather(1,b).squeeze(1)-terminal.gather(1,a).squeeze(1)
        result["matched"][name] = {"action_changes":int((a!=b).sum()),
                                   "changes_on_timing_separation":int(((a!=b).squeeze(1)&separated).sum()),
                                   "same_terminal_later_closure":int(((end_delta==0)&(delta<0)).sum()),
                                   "same_terminal_earlier_closure":int(((end_delta==0)&(delta>0)).sum()),
                                   "terminal_improved":int((end_delta<0).sum()),
                                   "terminal_worsened":int((end_delta>0).sum()),"mean_risk_delta":float(delta.mean())}
    return result


def run_trial(task,args,seed,sets):
    horizons,variants = state_settings(task)
    old = state_plant(task,variants["nominal"])
    last = next(reversed(variants))
    new = state_plant(task,variants[last])
    try:
        initial = sets["train"]["start"]
        a = teaching(task,old,initial,horizons,args.device)
        b = teaching(task,new,initial,horizons,args.device)
        torch.manual_seed(seed)
        teacher = nn.Sequential(nn.Linear(a[0].shape[-1],64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),
                                nn.Linear(64,5 if task=="cartpole" else 3)).to(args.device)
        generator = torch.Generator(device=args.device).manual_seed(seed+901)
        optimizer = torch.optim.AdamW(teacher.parameters(),lr=.001)
        for _ in range(700):
            ii = torch.randint(len(a[0]),(48,),device=args.device,generator=generator)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(teacher(a[0][ii]),a[1][ii]).backward()
            optimizer.step()
        preview = deepcopy(teacher)
        original = argparse.Namespace(device=args.device,updates=500,preview=250,weight=1.,tilt=3.,memory=256,
                                      margin=.35)
        repair(preview,b,(a[0],),teacher,original,seed+1709,"ft")
        rollin = preview if task=="cartpole" else teacher
        pool = archive(task,old,initial,horizons,rollin,preview,args.device)
        if len(pool[0])<original.memory:
            raise RuntimeError("Frozen training split has insufficient unique replay decisions")
        experiments,evidence = allocation_controls(pool,teacher,preview,original,seed+4167)
        if args.projection_audit:
            timing_memory = next(mem for tag,_,mem in experiments if tag=="timing_terminal_tilt")
            tests = ("ft", "uniform_distill", "prediction_terminal_tilt", "timing_terminal_tilt",
                     "timing_recovery_time_tilt")
            experiments = [trial for trial in experiments if trial[0] in tests]
            experiments.extend((method, method, timing_memory) for method in
                               ("distill", "terminal_projection", "recovery_projection"))
            if args.conditional_projection:
                experiments.append(("conditional_projection", "conditional_projection", timing_memory))
            if args.joint_projection:
                controls = ("ft", "uniform_distill", "prediction_terminal_tilt", "distill")
                experiments = [trial for trial in experiments if trial[0] in controls]
                if args.replay_projection:
                    prediction_memory = next(mem for tag,_,mem in experiments if tag == "prediction_terminal_tilt")
                    experiments.extend((method, method, prediction_memory) for method in
                                       ("step_recovery_joint_replay", "step_terminal_joint_replay"))
                else:
                    experiments.extend((method, method, timing_memory) for method in
                                       ("step_recovery", "step_recovery_joint", "step_terminal_joint"))
        if args.decision_audit:
            timing_memory = next(mem for tag,_,mem in experiments if tag=="timing_terminal_tilt")
            experiments.extend((f"timing_{method}_margin",method,timing_memory)
                               for method in ("terminal","recovery_time"))
            if args.conditional_timing:
                experiments.append(("timing_conditional_recovery_tilt","conditional_recovery_tilt",timing_memory))
        fits = {"frozen":teacher,"preview":preview}
        training = {}
        starting_actor = teacher if args.joint_projection else preview
        if args.joint_projection:
            original.preview = 0
        for tag,method,replay in experiments:
            model = deepcopy(starting_actor)
            started = time.perf_counter()
            counts = repair(model,b,replay,teacher,original,seed+131,method)
            training[tag] = {"seconds":time.perf_counter()-started, **(counts or {})}
            fits[tag] = model
        results = {}
        validation_only = args.decision_audit or args.projection_audit
        for role in ("validation",) if validation_only else ("validation","test"):
            data = sets[role]
            results[role] = {}
            for j,(name,settings) in enumerate(variants.items()):
                env = state_plant(task,settings)
                try:
                    results[role][name] = {}
                    for i,deadline in enumerate(horizons):
                        exists = data["viable_first_action"][:,j,i].any(-1)
                        results[role][name][str(deadline)] = {
                            m:simulate(task,env,p,data["start"],exists,deadline,args.device) for m,p in fits.items()}
                finally:
                    env.close()
        result = {"adapted_profile":last,"data_forks":len(pool[0]),"allocations":evidence,"data":results}
        if args.joint_projection:
            result["training"] = training
        if args.projection_audit:
            result["stochastic_longest"] = {}
            data = sets["validation"]
            deadline = max(horizons)
            uniforms = np.random.default_rng(seed + 27213).random((len(data["start"]), deadline))
            for profile in ("nominal", last):
                j = tuple(variants).index(profile)
                exists = data["viable_first_action"][:,j,horizons.index(deadline)].any(-1)
                env = state_plant(task,variants[profile])
                try:
                    result["stochastic_longest"][profile] = {
                        name: simulate(task, env, model, data["start"], exists, deadline, args.device, uniforms)
                        for name, model in fits.items()
                    }
                finally:
                    env.close()
        if args.decision_audit:
            val_starts = sets["validation"]["start"]
            result["decision_audit"] = {tag:decision_audit(archive(task,old,val_starts,horizons,actor,preview,args.device),
                                                          fits,original.tilt)
                                        for tag,actor in (("frozen_rollin",teacher),("preview_rollin",preview))}
        return result
    finally:
        old.close()
        new.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--task",choices=("cartpole","acrobot"),required=True)
    p.add_argument("--data",type=Path,default=Path("bench/v1"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--decision-audit",action="store_true",help="Fit matched margins and score only frozen validation")
    p.add_argument("--conditional-timing",action="store_true",help="Add outcome-mass-preserving timing supervision")
    p.add_argument("--projection-audit",action="store_true",help="Compare risk projections using only frozen validation")
    p.add_argument("--conditional-projection",action="store_true",help="Preserve the endpoint probability in the repair")
    p.add_argument("--joint-projection",action="store_true",help="Compare Adam-step corrections on validation only")
    p.add_argument("--replay-projection",action="store_true",help="Apply joint corrections to matched prediction replay")
    p.add_argument("--seeds",nargs="+",type=int,default=(6011,6029,6037))
    args = p.parse_args()
    if args.replay_projection:
        args.joint_projection = True
    if args.joint_projection:
        if args.conditional_projection:
            p.error("Choose one projection study")
        args.projection_audit = True
    if args.conditional_timing and not args.decision_audit:
        p.error("Conditional timing is currently a validation-only decision audit")
    if args.projection_audit and args.decision_audit:
        p.error("Choose one validation audit")
    if args.conditional_projection and not args.projection_audit:
        p.error("Conditional projection requires the projection audit")
    torch.set_num_threads(2)
    manifest = (args.data/"MANIFEST.json").read_bytes()
    record = json.loads(manifest)["tasks"][args.task]
    sets = {}
    for role,entry in record["splits"].items():
        if (args.decision_audit or args.projection_audit) and role=="test":
            continue
        path = args.data/entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry["sha256"]:
            raise RuntimeError(f"Frozen split checksum mismatch {role}")
        with np.load(path,allow_pickle=False) as saved:
            sets[role] = dict(saved)
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in ("benchmark_v1_exact_baselines.py","build_benchmark_v1.py","acrobot_recovery.py",
                 "actor_recovery_update.py","tworoom_geometry_gate.py",*SOURCES):
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    plan = "benchmark_v1_exact_baselines"
    if args.conditional_timing:
        plan = "benchmark_v1_conditional_timing"
    elif args.replay_projection:
        plan = "benchmark_v1_replay_step_projection"
    elif args.joint_projection:
        plan = "benchmark_v1_joint_projection"
    elif args.conditional_projection:
        plan = "benchmark_v1_conditional_projection"
    elif args.projection_audit:
        plan = "benchmark_v1_recovery_projection"
    elif args.decision_audit:
        plan = "benchmark_v1_decision_audit"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        part = root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="data"},"seed":seed,
                                        "benchmark_manifest_sha256":hashlib.sha256(manifest).hexdigest()})
        meta = {"sources":sources,"started":datetime.now(timezone.utc).isoformat(),"status":"running","command":sys.argv,
                "hardware":args.device}
        write_json(part/"metadata.json",meta)
        start = time.perf_counter()
        try:
            result = run_trial(args.task,args,seed,sets)
            write_json(part/"metrics.json",{**result,"seconds":time.perf_counter()-start})
            meta["status"] = "ok"
            h = str(max(record["deadlines"]))
            role = "validation" if args.decision_audit or args.projection_audit else "test"
            print(args.task,seed,{s:{m:sum(x["success"]) for m,x in result["data"][role][s][h].items()}
                                  for s in ("nominal",result["adapted_profile"])},flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
