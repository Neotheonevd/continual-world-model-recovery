"""Measure paired correction at decision states visited by an updated visual planner."""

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

import lewm_visual_conditional_replay as visual
import pusht_continual as replay
import pusht_data_bridge as bridge
import standard_visual as sv
from run import write_json


def images(plants):
    return [sv.shown_frame(plant.env) for plant in plants]


def apply(plants, commands):
    for plant, block in zip(plants, commands, strict=True):
        plant.execute(block)


def encode(base, plants, args):
    return visual.batch_encode(base, images(plants), args.device)


def reconstruct(args, validation, indices, profile, history, reference):
    plants = [visual.Plant(args.task, validation, index, profile) for index in indices]
    for block in history:
        apply(plants, block)
    if any(not np.array_equal(a,b) for a,b in zip(images(plants), reference, strict=True)):
        for plant in plants:
            plant.env.close()
        raise ValueError("Paired reconstruction changed the physical observation at the fork")
    return plants


def simulate(base, model, validation, indices, profile, history, reference, observed,
             goal, pending, args, stats, seed, tick, wait, keep_transition=False, fixed_first=None):
    plants = reconstruct(args, validation, indices, profile, history, reference)
    first_plan = None
    first_target = None
    rollout_steps = 0
    try:
        for step in range(tick, sv.BUDGET, sv.BLOCK):
            current = observed if step==tick else encode(base, plants, args)
            if keep_transition and step==tick+sv.BLOCK:
                first_target = current
            horizon = min(sv.HORIZON, (sv.BUDGET-step)//sv.BLOCK)
            proposed = visual.planner(model, current, goal, args, seed+step, stats, horizon)
            rollout_steps += len(plants)*args.samples*args.rounds*horizon
            if step==tick:
                first_plan = proposed
            delay = step-tick
            commands = pending[:,delay:delay+sv.BLOCK] if wait and delay<args.wait_blocks*sv.BLOCK else proposed[:,:sv.BLOCK]
            if step==tick and fixed_first is not None:
                commands = fixed_first
            apply(plants, commands)
        return np.array([p.hit for p in plants]), first_plan, rollout_steps, sum(p.elapsed for p in plants), first_target
    finally:
        for plant in plants:
            plant.env.close()


def normalized(commands, stats):
    command = torch.as_tensor(commands, dtype=stats[0].dtype, device=stats[0].device)
    return ((command-stats[0])/stats[1]).reshape(len(command),-1,sv.BLOCK*2)


def score(base, observed, goal, commands, stats):
    prediction = sv.rollout(base, observed, normalized(commands, stats)[:,None])[:,0,-1]
    return (prediction-goal).square().mean(-1).cpu().numpy()


@torch.no_grad()
def collect(base, model, validation, args, profile, stats, seed, replay_bank=None, rank_bank=None):
    repeats = getattr(args,"paired_repeats",1)
    for_training = replay_bank is not None or rank_bank is not None
    compare_models = rank_bank is not None and getattr(args,"old_proposals",False)
    goal_embeddings = visual.batch_encode(base, validation["frames"], args.device)
    count = min(len(goal_embeddings), args.limit) if args.limit is not None else len(goal_embeddings)
    first_options = argparse.Namespace(**{**vars(args), "samples":160, "rounds":16})
    rows = []
    costs = dict(early_rollout_steps=0, late_rollout_steps=0, target_rollout_steps=0,
                 rollin_rollout_steps=0, physical_steps=0)
    for tick in (5,10,15,20):
        assigned = list(range(tick//5-1,count,4))
        for offset in range(0,len(assigned),args.parallel):
            indices = assigned[offset:offset+args.parallel]
            goal = goal_embeddings[indices]
            plants = [visual.Plant(args.task,validation,index,profile) for index in indices]
            stream = seed*90739+tick*239+offset*67
            history = []
            try:
                for step in range(0,tick,sv.BLOCK):
                    before = encode(base,plants,args)
                    options = first_options if step==0 else args
                    plan = visual.planner(base if step==0 else model,before,goal,options,
                                          stream+step,stats,sv.HORIZON)
                    costs["rollin_rollout_steps"] += len(plants)*options.samples*options.rounds*sv.HORIZON
                    block = plan[:,:sv.BLOCK]
                    apply(plants,block)
                    history.append(block)
                reference = images(plants)
                observed = visual.batch_encode(base,reference,args.device)
                initial_hits = [p.hit for p in plants]
                costs["physical_steps"] += sum(p.elapsed for p in plants)
            finally:
                for plant in plants:
                    plant.env.close()

            pending = plan[:,sv.BLOCK:]
            fixed_old = None
            if compare_models:
                horizon = min(sv.HORIZON,(sv.BUDGET-tick)//sv.BLOCK)
                proposals = [visual.planner(m,observed,goal,args,stream+900+tick,stats,horizon)
                             for m in (base,model)]
                old_plan,pending = (p[:,:pending.shape[1]] for p in proposals)
                fixed_old = old_plan[:,:sv.BLOCK]
                costs["proposal_rollout_steps"] = costs.get("proposal_rollout_steps",0)+2*len(plants)*args.samples*args.rounds*horizon
            branch_hits = {}
            branches = [("early",stream+900,False),("late",stream+900,True)]
            for repeat in range(1,repeats):
                repeated_stream = stream+900+repeat*1000003
                branches.extend(((f"early_{repeat}",repeated_stream,False),(f"late_{repeat}",repeated_stream,True)))
            if not for_training:
                branches.append(("target",stream+500009,True))
            for arm,branch_seed,wait in branches:
                keep_transition = replay_bank is not None and arm=="early"
                fixed_first = fixed_old if compare_models and not wait else None
                if not compare_models and rank_bank is not None and arm.startswith("early_"):
                    fixed_first = fresh[:,:sv.BLOCK]
                hits, proposed, steps, physical, target = simulate(base,model,validation,indices,profile,history,
                    reference,observed,goal,pending,args,stats,branch_seed,tick,wait,keep_transition,fixed_first)
                if arm=="early":
                    fresh = old_plan if compare_models else proposed[:,:pending.shape[1]]
                    early_target = target
                branch_hits[arm] = hits
                costs[f"{arm.split('_')[0]}_rollout_steps"] += steps
                costs["physical_steps"] += physical
            early_hits = np.column_stack([branch_hits["early"],*[branch_hits[f"early_{k}"] for k in range(1,repeats)]])
            late_hits = np.column_stack([branch_hits["late"],*[branch_hits[f"late_{k}"] for k in range(1,repeats)]])
            if for_training:
                # Skip incomplete transitions stopped by earlier physical success.
                early = branch_hits["early"]
                keep = (np.asarray(initial_hits)==0)&((early==0)|(early>=tick+sv.BLOCK))
                controls = normalized(fresh[:,:sv.BLOCK],stats)[:,0]
                if replay_bank is not None:
                    for i in np.flatnonzero(keep):
                        transition = (observed[i],controls[i],early_target[i],early[i]>0,branch_hits["late"][i]==0)
                        if repeats>1:
                            transition += (early_hits[i]>0,late_hits[i]>0)
                        replay_bank.append(transition)
                if rank_bank is not None:
                    choices = torch.stack((normalized(fresh,stats),normalized(pending,stats)),dim=1)
                    for i in np.flatnonzero(np.asarray(initial_hits)==0):
                        rank_bank.append((observed[i],goal[i],choices[i],early_hits[i]>0,late_hits[i]>0))
                for i,index in enumerate(indices):
                    rows.append({"episode":int(validation["episode"][index]),"tick":tick,
                                 "prefix_hit":initial_hits[i],"transition_saved":bool(keep[i]),
                                 "early_hit":int(early_hits[i,0]),"late_hit":int(late_hits[i,0])})
                    if repeats>1:
                        rows[-1].update(early_repeat_hits=early_hits[i].tolist(),late_repeat_hits=late_hits[i].tolist())
                continue
            witness = reconstruct(args,validation,indices,profile,history,reference)
            try:
                apply(witness,pending)
                terminal = [p.hit for p in witness]
                costs["physical_steps"] += sum(p.elapsed for p in witness)
            finally:
                for plant in witness:
                    plant.env.close()
            predicted = sv.rollout(base,before,normalized(history[-1],stats)[:,None])[:,0,0]
            prior_error = (predicted-observed).square().mean(-1).cpu().numpy()
            goal_distance = (goal-observed).square().mean(-1).cpu().numpy()
            old_margin = score(base,observed,goal,pending,stats)-score(base,observed,goal,fresh,stats)
            for i,index in enumerate(indices):
                rows.append({"episode":int(validation["episode"][index]),"tick":tick,
                             "prefix_hit":initial_hits[i],"terminal_hit":terminal[i],
                             "prior_error":float(prior_error[i]),"old_margin":float(old_margin[i]),
                             "goal_distance":float(goal_distance[i]),
                             **{f"{arm}_hit":int(branch_hits[arm][i]) for arm in ("early","late","target")}})
                if repeats>1:
                    rows[-1].update(early_repeat_hits=early_hits[i].tolist(),late_repeat_hits=late_hits[i].tolist())
    if len(rows)!=count or len({r["episode"] for r in rows})!=count:
        raise ValueError("Decision sampling must produce exactly one row per source episode")
    paired_budget = costs["early_rollout_steps"]==costs["late_rollout_steps"]
    target_budget = for_training or costs["target_rollout_steps"]*repeats==costs["early_rollout_steps"]
    if not paired_budget or not target_budget:
        raise ValueError("Paired branches must use identical realized search budgets")
    return {"rows":rows,"costs":costs}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_subset(data, mechanism):
    count = len(data["episode"])
    if count!=128:
        raise ValueError("Expected the 128 frozen v1 visual test episodes")
    permutation = np.random.default_rng(87311).permutation(count)
    indices = np.sort(permutation[:48] if mechanism else permutation[48:])
    return {k:[v[i] for i in indices] if k=="frames" else v[indices]
            if isinstance(v,np.ndarray) and v.ndim and len(v)==count else v for k,v in data.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--task",choices=("pusht","reacher"),required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=(4703,4711))
    parser.add_argument("--data",type=Path,default=Path("bench/v1"))
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--published-action-stats",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--mechanism-holdout",action="store_true")
    parser.add_argument("--paired-repeats",type=int,choices=(1,2,4,6),default=1)
    parser.add_argument("--samples",type=int,default=64)
    parser.add_argument("--rounds",type=int,default=8)
    parser.add_argument("--parallel",type=int,default=6)
    parser.add_argument("--wait-blocks",type=int,choices=(1,3),default=1)
    parser.add_argument("--updates",type=int,default=64)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--lr",type=float,default=.0003)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest = args.data/"MANIFEST.json"
    definitions = json.loads(manifest.read_bytes())["tasks"][args.task]["splits"]
    sets = {}
    scored_split = "test" if args.mechanism_holdout else "validation"
    for role,subset in (("train","train"),("validation",scored_split)):
        path = args.data/definitions[subset]["file"]
        if digest(path)!=definitions[subset]["sha256"]:
            raise ValueError(f"Frozen {role} hash mismatch")
        sets[role] = bridge.load_windows(path)
    if args.mechanism_holdout:
        sets["validation"] = test_subset(sets["validation"],mechanism=True)
    with np.load(args.published_action_stats,allow_pickle=False) as calibration:
        stats = tuple(torch.as_tensor(calibration[k],device=args.device,dtype=torch.float32)
                      for k in ("norm_mean","norm_std"))
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in (Path(__file__).name,*visual.SOURCES,"tworoom_certificate.py","tworoom_recovery.py"):
        source = Path(__file__).with_name(name)
        (root/name).write_bytes(source.read_bytes())
        sources[name] = digest(source)
    plan = "lewm_visited_timing.md" if args.wait_blocks==1 else "lewm_visited_delay_length.md"
    if args.paired_repeats>1:
        plan = "lewm_repeated_forks.md"
    if args.mechanism_holdout:
        plan = "lewm_independent_forks.md"
    (root/"plan.md").write_bytes((Path("configs")/plan).read_bytes())
    base = sv.load_model(args.bundle,args.task,args.device)
    old = visual.collect(base,sets["train"],args,"nominal",stats)
    new = visual.collect(base,sets["train"],args,"rotation_35",stats)
    for seed in args.seeds:
        output = root/str(seed)
        output.mkdir()
        config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        write_json(output/"config.json",{**config,"seed":seed,"manifest_sha256":digest(manifest),
            "action_scaler_sha256":digest(args.published_action_stats)})
        meta = {"sources":sources,"started":datetime.now(timezone.utc).isoformat(),"status":"running",
                "command":sys.argv}
        write_json(output/"metadata.json",meta)
        start = time.perf_counter()
        try:
            model = deepcopy(base)
            replay.train(model,new,old,"mir",args,seed+1253)
            result = {p:collect(base,model,sets["validation"],args,p,stats,seed)
                      for p in ("nominal","rotation_35")}
            write_json(output/"metrics.json",{"profiles":result,"seconds":time.perf_counter()-start})
            print(args.task,seed,{p:len(y["rows"]) for p,y in result.items()},flush=True)
            meta["status"] = "ok"
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(output/"metadata.json",meta)


if __name__ == "__main__":
    main()
