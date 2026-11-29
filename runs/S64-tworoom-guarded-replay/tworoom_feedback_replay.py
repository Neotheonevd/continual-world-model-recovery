"""Measure and use feedback-based recovery evidence in visual transition replay."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_certificate import PlantBound, evaluate, position
from tworoom_recovery import ALL_SEEDS, held_cases, path_to_goal, training_set
from tworoom_recovery_delay import SOURCES
from tworoom_recovery_suite import transform
from tworoom_reachability import RoomReachability
from visual_actuator_context import ActionAdapter


IDENTITY = np.eye(2,dtype=np.float32)


@dataclass
class Anchor:
    scene: int
    pos: np.ndarray
    source: torch.Tensor
    first: np.ndarray
    fixed: np.ndarray


@torch.no_grad()
def planned(model, current, goals, ids, args, seed, stamp, horizon):
    blocks = []
    for i in range(0,len(ids),args.parallel):
        end = i+args.parallel
        draws = [torch.randn((args.rounds,args.samples,horizon,sv.BLOCK,2),device=args.device,
                             generator=torch.Generator(device=args.device).manual_seed(seed*5167+stamp*7181+int(k)))
                 for k in ids[i:end]]
        output = bridge.cem(model,current[i:end],goals[i:end],args.samples,args.rounds,None,
                            horizon=horizon,draws=torch.stack(draws,dim=1))
        blocks.append(sv.decode_actions(output,model.mean,model.scale).cpu().numpy())
    return np.concatenate(blocks)


def physical_witness(env, target, limit):
    """Return an actual successful route, and a bound on the native steps used."""
    q = position(env)
    used = 0
    try:
        direct = []
        for _ in range(limit):
            delta = target-position(env)
            command = delta/max(float(abs(delta).max()),1.)
            if not np.any(command):
                break
            direct.append(command)
            reached = bridge.step(env,[command])
            used += 1
            if reached:
                return direct,used
        env._set_state(q.copy())
        route = path_to_goal(env,IDENTITY)
        return (route if route is not None and len(route)<=limit else None),used+(len(route) if route is not None else 40)
    finally:
        env._set_state(q.copy())


@torch.no_grad()
def anchor_pool(base, old, preview, scene, envs, goals, args, seed):
    active = np.ones(len(envs),dtype=bool)
    physical_steps = 0
    pool = {}
    for t in range(0,args.budget,sv.BLOCK):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        left = args.budget-t
        vision = sv.encode(base,[sv.shown_frame(envs[i]) for i in ids],args.device)
        current,reference = (planned(model,vision,goals[ids],ids,args,seed,t,left//sv.BLOCK) for model in (preview,old))
        subset = []
        for j,i in enumerate(ids):
            env = envs[i]
            q = position(env)
            route,count = physical_witness(env,scene["goal"][i],left)
            physical_steps += count
            a,b = current[j,0],reference[j,0]
            if route is not None:
                c = np.zeros_like(a)
                c[:min(sv.BLOCK,len(route))] = route[:sv.BLOCK]
                first = np.stack((a,b,c,.5*(a+b)))
                fixed = np.repeat(current[j,None],len(first),axis=0)
                fixed[:,0] = first
                subset.append(Anchor(int(i),q,vision[j],first,fixed))
            active[i] = not bridge.step(env,a)
        if subset:
            pool[t] = subset
    return pool,physical_steps


def transition(env, command, bound, goal, t, deadline, lower, upper, solver):
    probe_steps = 0
    for index,action in enumerate(command,1):
        previous = position(env)
        complete = bridge.step(env,[action])
        state = position(env)
        if np.max(abs(bound.projected(state)-bound.projected(previous)))>bound.speed+5e-5:
            raise RuntimeError("A physical transition violated the certificate premise")
        if any(bound.forward_coordinate(state[bound.normal],d)-bound.forward_coordinate(previous[bound.normal],d)
               >bound.speed+5e-5 for d in (-1,1)):
            raise RuntimeError("A physical transition violated the directed bound")
        stamp = t+index
        if complete:
            if lower>0:
                raise RuntimeError("Successful branch contradicted an impossibility certificate")
            return True,index,0.,0.,probe_steps
        left = deadline-stamp
        outside = solver is not None and solver.impossible(state,left)
        if outside or bound.directed_distance(state,goal)>left+1e-4:
            lower = max(lower,(deadline-stamp+1)/deadline)
        elif solver is not None and lower==0 and left>0:
            witness,checked = solver.witness(env,left)
            probe_steps += checked
            if witness is not None:
                upper = min(upper,left/deadline)
    if lower>upper+1e-9:
        raise RuntimeError("Inconsistent recovery label interval")
    return False,len(command),lower,upper,probe_steps


@torch.no_grad()
def branches(base, preview, scene, envs, goals, plants, pool, args, seed, *, feedback, solvers):
    collection = []
    physical_steps = 0
    replans = 0
    for stamp, anchors in pool.items():
        ids = np.repeat([x.scene for x in anchors],4)
        start = np.repeat(np.stack([x.pos for x in anchors]),4,axis=0)
        first = np.concatenate([x.first for x in anchors])
        fixed = np.concatenate([x.fixed for x in anchors])
        lower = np.zeros(len(ids))
        upper = np.full(len(ids),(args.budget-stamp)/args.budget)
        current = start.copy()
        active = np.ones(len(ids),dtype=bool)
        frames = []
        valid = []
        encoding = []
        for t in range(stamp,args.budget,sv.BLOCK):
            rows = np.flatnonzero(active)
            if not len(rows):
                break
            if t==stamp:
                moves = first
            elif feedback:
                rgb = sv.encode(base,[encoding[j] for j in rows],args.device)
                moves = planned(preview,rgb,goals[ids[rows]],ids[rows],args,seed,t,(args.budget-t)//sv.BLOCK)[:,0]
                replans += len(rows)
            else:
                moves = fixed[rows,(t-stamp)//sv.BLOCK]
            encoding = [None]*len(ids)
            for j,row in enumerate(rows):
                i = ids[row]
                env = envs[i]
                goal = scene["goal"][i]
                env._set_state(current[row].copy())
                done,used,lower[row],upper[row],extra = transition(
                    env,moves[j],plants[i],goal,t,args.budget,lower[row],upper[row],solvers[i])
                physical_steps += used+extra
                current[row] = position(env)
                active[row] = not done
                if feedback and (active[row] or t==stamp):
                    encoding[row] = sv.shown_frame(env).copy()
                if feedback and t==stamp:
                    frames.append(encoding[row])
                    valid.append(used==sv.BLOCK)
                left = args.budget-t-sv.BLOCK
                if solvers[i] is None and active[row] and lower[row]==0 and left>0:
                    proof,count = physical_witness(env,goal,left)
                    physical_steps += count
                    if proof is not None:
                        upper[row] = min(upper[row],left/args.budget)
        lower[active] = np.maximum(lower[active],1/args.budget)
        if np.any(lower>upper+1e-9):
            raise RuntimeError("Final branch bounds are invalid")
        collection.append((lower.reshape(-1,4),upper.reshape(-1,4),(~active).reshape(-1,4),frames,valid))
    return collection,{"native_action_calls_upper":physical_steps,"replanned_blocks":replans}


def priorities(rows):
    low = np.concatenate([r[0] for r in rows])
    high = np.concatenate([r[1] for r in rows])
    hit = np.concatenate([r[2] for r in rows])
    dominance = (low[:,:,None]-high[:,None,:]).clip(min=0.)
    terminal = hit[:,:,None]!=hit[:,None,:]
    timing = dominance*(~terminal)
    support = (timing+timing.transpose(0,2,1)).max(-1)
    metrics = {"anchors":len(low),"proved_better_than_preview":int((dominance[:,0]>0).any(-1).sum()),
               "tied_terminal_order":int((timing>0).any(axis=(1,2)).sum()),
               "tied_terminal_better_than_preview":int((timing[:,0]>0).any(-1).sum()),
               "confirmed_successes":int(hit.sum()),"point_labels":int((low==high).sum())}
    return terminal.mean(-1),support,metrics


@torch.no_grad()
def archive(base, old, preview, scene, args, seed):
    envs = [sv.make_env("tworoom") for _ in scene["episode"]]
    try:
        for i,env in enumerate(envs):
            bridge.initialize(env,scene,i,"tworoom")
        plants = [PlantBound.from_env(env) for env in envs]
        solvers = [None]*len(envs)
        known_prefix_checks = 0
        if args.refined_labels:
            for i,env in enumerate(envs):
                solver = RoomReachability(env,scene["goal"][i],args.budget)
                solvers[i] = solver
                for stamp,command in enumerate(scene["witness_commands"][i][0]):
                    if solver.impossible(position(env),args.budget-stamp):
                        raise RuntimeError("The backward cover excluded a verified successful path")
                    known_prefix_checks += 1
                    if bridge.step(env,[command]):
                        break
                else:
                    raise RuntimeError("Original training witness failed native replay")
                bridge.initialize(env,scene,i,"tworoom")
        goals = sv.encode(base,scene["frames"],args.device)
        pool,rollin_steps = anchor_pool(base,old,preview,scene,envs,goals,args,seed)
        if not pool:
            raise RuntimeError("No witnessed anchors")
        fixed,cost_fixed = branches(base,preview,scene,envs,goals,plants,pool,args,seed,feedback=False,solvers=solvers)
        feedback,cost_feedback = branches(base,preview,scene,envs,goals,plants,pool,args,seed,feedback=True,solvers=solvers)
        terminal,timing,evidence = priorities(feedback)
        _,_,open_evidence = priorities(fixed)
        flattened = [a for anchors in pool.values() for a in anchors]
        state = torch.stack([a.source for a in flattened])
        controls = torch.as_tensor(np.stack([a.first for a in flattened]),device=args.device,dtype=state.dtype)
        controls = ((controls-old.mean)/old.scale).flatten(-2).unsqueeze(2)
        rgb = [frame for batch in feedback for frame in batch[3]]
        target = torch.cat([sv.encode(base,rgb[i:i+64],args.device) for i in range(0,len(rgb),64)]).reshape(len(state),4,-1)
        valid = torch.as_tensor([v for batch in feedback for v in batch[4]],device=args.device).reshape(len(state),4)
        terminal = torch.as_tensor(terminal,device=args.device,dtype=state.dtype)
        timing = torch.as_tensor(timing,device=args.device,dtype=state.dtype)
        after = (sv.rollout(preview,state,controls)[:,:,0]-target).square().mean(-1)
        before = (sv.rollout(old,state,controls)[:,:,0]-target).square().mean(-1)
        pred_rank = (after-before).argsort(dim=-1).argsort(dim=-1).to(state.dtype)/3
        weights = {"uniform":torch.ones_like(terminal),"prediction":1.+pred_rank,
                   "terminal":1.+terminal,"recovery":1.+terminal+timing}
        weights = {k:w*valid for k,w in weights.items()}
        keep = valid.any(-1)
        if not keep.any():
            raise RuntimeError("No complete action-block transition for training")
        summary = {"feedback":{**evidence,**cost_feedback},"fixed_suffix":{**open_evidence,**cost_fixed},
                   "rollin_probe_action_calls_upper":rollin_steps,"complete_transitions":int(valid.sum()),
                   "weights_changed_anchors":int((weights["recovery"]!=weights["terminal"]).any(-1).sum())}
        if args.refined_labels:
            summary["native_witness_prefix_checks"] = known_prefix_checks
            summary["outer_cover_merges"] = sum(s.outer_truncations for s in solvers)
            summary["inner_cover_truncations"] = sum(s.inner_truncations for s in solvers)
        return (state[keep],controls[keep],target[keep]),{k:v[keep] for k,v in weights.items()},summary
    finally:
        for env in envs:
            env.close()


def transition_loss(archive, weights, stats, args, seed):
    rng = torch.Generator(device=args.device).manual_seed(seed+519)
    identity = torch.eye(2,device=args.device)

    def loss(model):
        ids = torch.randint(len(weights),(min(len(weights),16),),device=args.device,generator=rng)
        state,controls,target = (v[ids] for v in archive)
        next_state = sv.rollout(ActionAdapter(model,identity,stats),state,controls)[:,:,0]
        emphasis = weights[ids]
        return args.weight*((next_state-target).square().mean(-1)*emphasis).sum()/emphasis.sum()

    return loss


def guarded_repair(model, saved, weights, stats, validation, args, seed, *, protected):
    """Apply a small, measured correction to an already adapted visual model."""
    model.action_encoder.requires_grad_(True)
    model.pred_proj.requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    criterion = pc.DynamicsLoss(model)
    rng = torch.Generator(device=args.device).manual_seed(seed+9043)
    wrapped = ActionAdapter(model,torch.eye(2,device=args.device),stats)
    def new_loss():
        return criterion(*validation).mean()

    def old_loss(ids):
        state,controls,target = (v[ids] for v in saved)
        estimate = sv.rollout(wrapped,state,controls)[:,:,0]
        emphasis = weights[ids]
        return ((estimate-target).square().mean(-1)*emphasis).sum()/emphasis.sum()

    initial = float(new_loss().detach())
    budget = initial*(1.+args.calibration_tolerance)
    accepted,projections,proposals = 0,0,0
    largest = initial
    for _ in range(args.corrections if len(weights) else 0):
        ids = torch.randint(len(weights),(min(16,len(weights)),),device=args.device,generator=rng)
        preservation = old_loss(ids)
        start = float(preservation.detach())
        direction = torch.autograd.grad(preservation,parameters)
        if protected:
            new_gradient = torch.autograd.grad(new_loss(),parameters)
            product = sum((d*g).sum() for d,g in zip(direction,new_gradient,strict=True))
            if product<0:
                scale = product/sum(g.square().sum() for g in new_gradient).clamp_min(1e-16)
                direction = tuple(d-scale*g for d,g in zip(direction,new_gradient,strict=True))
                projections += 1
        size = sum(d.square().sum() for d in direction).sqrt()
        if size<1e-12:
            continue
        with torch.no_grad():
            original = [p.detach().clone() for p in parameters]
            accepted_now = False
            for shrink in (1.,.5,.25,.125):
                magnitude = shrink*args.correction_norm/size
                for p,v,d in zip(parameters,original,direction,strict=True):
                    p.copy_(v-magnitude*d)
                proposals += 1
                value = float(new_loss())
                if np.isfinite(value) and (not protected or value<=budget) and float(old_loss(ids))<start:
                    accepted += 1
                    largest = max(largest,value)
                    accepted_now = True
                    break
            if not accepted_now:
                for p,v in zip(parameters,original,strict=True):
                    p.copy_(v)
    final = float(new_loss().detach())
    model.requires_grad_(False)
    return {"initial_calibration_mse":initial,"final_calibration_mse":final,"largest_accepted_calibration_mse":largest,
            "calibration_limit":budget,"accepted":accepted,"evaluated_proposals":proposals,
            "gradient_projections":projections,"memory_rows":len(weights)}


def trial(base,args,seed):
    slot = ALL_SEEDS.index(seed)
    shifted = transform(35)
    source = training_set(seed)
    u = torch.as_tensor(source["train_commands"],device=args.device)
    stats = u.mean((0,1)),u.std((0,1))
    identity = torch.eye(2,device=args.device)
    memory = pc.record(base,stats,source,"train",None,args.device,"tworoom")
    fresh = pc.record(base,stats,source,"train",shifted,args.device,"tworoom")
    preview = deepcopy(base)
    pc.train(preview,fresh,memory,"ft",argparse.Namespace(**{**vars(args),"updates":50}),seed+3169)
    old = ActionAdapter(base,identity,stats)
    start_range = 1500000 if args.guarded_repair else 1300000
    training,_ = held_cases(seed,args.train_scenes,(38.,77.),True,generation_start=start_range+5000*slot,
                            gains=(None,),budget=args.budget,return_commands=args.refined_labels)
    saved,weights,evidence = archive(base,old,ActionAdapter(preview,identity,stats),training,args,seed+89)
    print(seed,"paired continuation evidence",evidence,flush=True)
    fits = {"frozen":old,"preview":ActionAdapter(preview,identity,stats)}
    methods = ("uniform","prediction","terminal","recovery") if not args.guarded_repair else ("terminal","recovery")
    for method in ("mir",*methods):
        model = deepcopy(preview)
        extra = None if method=="mir" else transition_loss(saved,weights[method],stats,args,seed)
        pc.train(model,fresh,memory,"mir",args,seed+6179,additional_loss=extra)
        fits[method] = ActionAdapter(model,identity,stats)
    correction = {}
    if args.guarded_repair:
        validation = pc.record(base,stats,source,"old_test",shifted,args.device,"tworoom")
        timing = (weights["recovery"]-weights["terminal"]).clamp_min(0.)
        relevant = timing.any(-1)
        subset = tuple(x[relevant] for x in saved)
        for name,emphasis,protected in (("guarded_terminal",weights["terminal"],True),
                                        ("unguarded_timing",timing,False),("guarded_timing",timing,True)):
            model = deepcopy(fits["terminal"].base)
            correction[name] = guarded_repair(model,subset,emphasis[relevant],stats,validation,args,seed,protected=protected)
            fits[name] = ActionAdapter(model,identity,stats)
            print(seed,name,correction[name],flush=True)
    eval_range = 1600000 if args.guarded_repair else 1400000
    scenes,witness = held_cases(seed,args.trials,(38.,77.),True,generation_start=eval_range+5000*slot,
                                 gains=(None,shifted),budget=args.budget)
    results = {name:{d:evaluate(base,[model],scenes,args,seed+19,args.budget,gain=shift,directed=True)
                     for d,shift in (("old",None),("new",shifted))} for name,model in fits.items()}
    if any(v["projection_errors"] for d in results.values() for v in d.values()):
        raise RuntimeError("The speed premise failed in visual evaluation")
    return {"methods":results,"coverage":evidence,"eval_episodes":scenes["episode"].tolist(),"witness_lengths":witness,
            "correction":correction}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",type=int,nargs="+",choices=ALL_SEEDS,default=(2953,2969))
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--train-scenes",type=int,default=16)
    parser.add_argument("--trials",type=int,default=16)
    parser.add_argument("--samples",type=int,default=128)
    parser.add_argument("--rounds",type=int,default=12)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--updates",type=int,default=60)
    parser.add_argument("--budget",type=int,default=25)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--lr",type=float,default=.00035)
    parser.add_argument("--weight",type=float,default=.5)
    parser.add_argument("--refined-labels",action="store_true")
    parser.add_argument("--guarded-repair",action="store_true")
    parser.add_argument("--corrections",type=int,default=24)
    parser.add_argument("--correction-norm",type=float,default=.025)
    parser.add_argument("--calibration-tolerance",type=float,default=.01)
    args = parser.parse_args()
    if not 0<args.budget<=sv.HORIZON*sv.BLOCK or args.budget%sv.BLOCK:
        parser.error("The deadline must be within the planner horizon and block-aligned")
    if args.guarded_repair and not args.refined_labels:
        parser.error("Guarded repair requires physical timing labels")
    if args.corrections<1 or not 0<args.correction_norm<np.inf or not 0<=args.calibration_tolerance<np.inf:
        parser.error("Guarded-repair sizes and tolerance must be finite and valid")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in ("tworoom_feedback_replay.py","tworoom_reachability.py",*SOURCES):
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    protocol = "tworoom_reachability_replay" if args.refined_labels else "tworoom_feedback_replay"
    if args.guarded_repair:
        protocol = "tworoom_guarded_replay"
    (root/"plan.md").write_bytes(Path(f"configs/{protocol}.md").read_bytes())
    base = sv.load_model(args.bundle,"tworoom",args.device)
    for seed in args.seeds:
        part = root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed})
        meta = {"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
                "command":sys.argv,"torch":torch.__version__,
                "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        began = time.perf_counter()
        try:
            out = trial(base,args,seed)
            write_json(part/"metrics.json",{**out,"seconds":time.perf_counter()-began})
            meta["status"] = "ok"
            print(seed,{m:{d:sum(v["success"]) for d,v in runs.items()} for m,runs in out["methods"].items()},flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
