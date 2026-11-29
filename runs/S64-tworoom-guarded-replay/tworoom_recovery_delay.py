"""Apply recovery-time interval distillation to a continuous visual planner."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_certificate import PlantBound, evaluate, position
from tworoom_recovery import ALL_SEEDS, held_cases, path_to_goal, training_set
from tworoom_recovery_suite import transform
from visual_actuator_context import ActionAdapter
from visual_two_probe import plan


SOURCES = ("tworoom_recovery_delay.py","tworoom_certificate.py","tworoom_recovery.py","tworoom_recovery_suite.py",
           "visual_two_probe.py","visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py",
           "standard_visual.py","pusht_data_bridge.py","pusht_continual.py","pusht_witness.py",
           "protection.py","propagation.py","run.py")


def witness_length(env):
    original = position(env)
    actions = path_to_goal(env,np.eye(2,dtype=np.float32))
    env._set_state(original)
    return actions


def fork(env, start, branch, step, deadline, bound, goal):
    env._set_state(start.copy())
    lower,upper = 0.,1.
    limit = None
    checked = 0
    for offset,action in enumerate(branch,1):
        stamp = step+offset
        found = bridge.step(env,[action])
        checked += 1
        if found:
            if limit is not None:
                raise RuntimeError("Visual continuation contradicted a physical certificate")
            return 0.,0.,True,checked
        if limit is None and bound.directed_distance(position(env),goal)>deadline-stamp+1e-4:
            limit = stamp
            lower = (deadline-stamp+1)/deadline
        if limit is None and offset%sv.BLOCK==0 and stamp<deadline:
            known = witness_length(env)
            checked += len(known) if known is not None else 40
            if known is not None and len(known)<=deadline-stamp:
                upper = (deadline-stamp)/deadline
    lower = max(lower,1/deadline)
    if lower>upper+1e-9:
        raise RuntimeError("Invalid two-sided recovery labels")
    return lower,upper,False,checked


@torch.no_grad()
def archive(base, old, preview, scene, args, seed):
    envs = [sv.make_env("tworoom") for _ in scene["episode"]]
    goals = sv.encode(base,scene["frames"],args.device)
    starts, targets, bank, horizons, bounds, hits = [],[],[],[],[],[]
    checks = 0
    active = np.ones(len(envs),dtype=bool)
    try:
        for i,env in enumerate(envs):
            bridge.initialize(env,scene,i,"tworoom")
        plants = [PlantBound.from_env(env) for env in envs]
        for t in range(0,args.budget,sv.BLOCK):
            ids = np.flatnonzero(active)
            if not len(ids):
                break
            horizon = (args.budget-t)//sv.BLOCK
            current = sv.encode(base,[sv.shown_frame(envs[i]) for i in ids],args.device)
            output = [plan([network],current,goals[ids],np.zeros(len(ids),dtype=int),args,seed,t,horizon).cpu().numpy()
                      for network in (preview,old)]
            for j,i in enumerate(ids):
                env = envs[i]
                q = position(env)
                witness = witness_length(env)
                favored = output[0][j,0]
                previous = output[1][j,0]
                if witness is not None and len(witness)<=args.budget-t:
                    proof = np.zeros_like(favored)
                    proof[:min(len(witness),sv.BLOCK)] = witness[:sv.BLOCK]
                    first = (favored,previous,proof,.5*(favored+previous))
                    plans = np.repeat(output[0][j,None],len(first),axis=0)
                    plans[:,0] = np.stack(first)
                    tags = [fork(env,q,commands.reshape(-1,2),t,args.budget,plants[i],scene["goal"][i]) for commands in plans]
                    starts.append(current[j])
                    targets.append(goals[i])
                    bank.append(np.pad(plans,((0,0),(0,sv.HORIZON-horizon),(0,0),(0,0))))
                    horizons.append(horizon-1)
                    bounds.append([tag[:2] for tag in tags])
                    hits.append([tag[2] for tag in tags])
                    checks += sum(tag[3] for tag in tags)
                env._set_state(q.copy())
                active[i] = not bridge.step(env,favored)
        if not starts:
            raise RuntimeError("No initially witnessed candidate forks for the visual pilot")
        actions = torch.as_tensor(np.stack(bank),device=args.device,dtype=goals.dtype)
        actions = ((actions-old.mean)/old.scale).flatten(-2)
        clocks = torch.as_tensor(bounds,device=args.device,dtype=goals.dtype)
        success = torch.as_tensor(hits,device=args.device)
        gap = (clocks[:,:,0]-clocks[:,:,1].min(-1,keepdim=True).values).clamp_min(0.)
        better = clocks[:,0:1,0]>clocks[:,:,1]
        summary = {"states":len(starts),"branches":len(starts)*4,"had_verified_better":int(better.any(-1).sum()),
                   "terminal_tied_verified_better":int((better & (success==success[:,0:1])).any(-1).sum()),
                   "count_uncertain":int((clocks[:,:,0]<clocks[:,:,1]).sum()),"physical_probe_step_budget_upper":checks}
        return (torch.stack(starts),torch.stack(targets),actions,torch.tensor(horizons,device=args.device)),gap,success,summary
    finally:
        for env in envs:
            env.close()


def logits(model, pairs, rows):
    start,goal,actions,horizon = (x[rows] for x in pairs)
    anticipated = sv.rollout(model,start,actions)[torch.arange(len(rows),device=start.device),:,horizon]
    return -(anticipated-goal[:,None]).square().mean(-1)/.05


def teacher_loss(pairs, targets, stats, args, seed):
    rng = torch.Generator(device=args.device).manual_seed(seed+519)
    identity = torch.eye(2,device=args.device)

    def loss(model):
        rows = torch.randint(len(targets),(min(12,len(targets)),),generator=rng,device=args.device)
        student = logits(ActionAdapter(model,identity,stats),pairs,rows).log_softmax(-1)
        return args.weight*F.kl_div(student,targets[rows],reduction="batchmean")

    return loss


def trial(base, args, seed):
    slot = ALL_SEEDS.index(seed)
    shifted = transform(args.rotation)
    source = training_set(seed)
    commands = torch.as_tensor(source["train_commands"],device=args.device)
    stats = commands.mean((0,1)),commands.std((0,1))
    identity = torch.eye(2,device=args.device)
    memory = pc.record(base,stats,source,"train",None,args.device,"tworoom")
    fresh = pc.record(base,stats,source,"train",shifted,args.device,"tworoom")
    preview = deepcopy(base)
    pc.train(preview,fresh,memory,"ft",argparse.Namespace(**{**vars(args),"updates":args.preview}),seed+3169)
    wrapped = lambda net: ActionAdapter(net,identity,stats)
    old = wrapped(base)
    scenes,_ = held_cases(seed,args.train_scenes,(38.,77.),True,generation_start=1100000+5000*slot,gains=(None,),budget=args.budget)
    pairs,gap,success,coverage = archive(base,old,wrapped(preview),scenes,args,seed+89)
    print(seed,"candidate evidence",coverage,flush=True)
    rows = torch.arange(len(gap),device=args.device)
    with torch.no_grad():
        prior = logits(old,pairs,rows)
        terminal = (~success).to(prior.dtype)-((~success).all(-1,keepdim=True)).to(prior.dtype)
        targets = {"distill":prior.softmax(-1),"terminal":(prior-3*terminal).softmax(-1),
                   "recovery":(prior-3*gap).softmax(-1)}
    fits = {"frozen":old}
    for name in ("mir",*targets):
        model = deepcopy(preview)
        extra = None if name=="mir" else teacher_loss(pairs,targets[name],stats,args,seed)
        repair = argparse.Namespace(**{**vars(args),"updates":args.updates-args.preview})
        pc.train(model,fresh,memory,"mir",repair,seed+6179,additional_loss=extra)
        fits[name] = wrapped(model)
    evaluation,witnesses = held_cases(seed,args.trials,(38.,77.),True,generation_start=1200000+5000*slot,
                                     gains=(None,shifted),budget=args.budget)
    results = {name:{d:evaluate(base,[model],evaluation,args,seed+19,args.budget,gain=shift,directed=True)
                     for d,shift in (("old",None),("new",shifted))} for name,model in fits.items()}
    if any(v["projection_errors"] for domain in results.values() for v in domain.values()):
        raise RuntimeError("The TwoRoom rollout violates the physical speed premise")
    return {"methods":results,"coverage":coverage,"eval_episodes":evaluation["episode"].tolist(),"witness_lengths":witnesses}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name",required=True)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    ap.add_argument("--seeds",nargs="+",type=int,choices=ALL_SEEDS,default=(2927,2963))
    ap.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    ap.add_argument("--budget",type=int,default=25)
    ap.add_argument("--rotation",type=int,choices=(35,90),default=90)
    ap.add_argument("--train-scenes",type=int,default=24)
    ap.add_argument("--trials",type=int,default=16)
    ap.add_argument("--preview",type=int,default=50)
    ap.add_argument("--updates",type=int,default=110)
    ap.add_argument("--lr",type=float,default=.00035)
    ap.add_argument("--batch",type=int,default=24)
    ap.add_argument("--weight",type=float,default=.3)
    ap.add_argument("--samples",type=int,default=128)
    ap.add_argument("--rounds",type=int,default=12)
    ap.add_argument("--parallel",type=int,default=8)
    args = ap.parse_args()
    if not 0<args.preview<args.updates or not 0<args.budget<=sv.HORIZON*sv.BLOCK or args.budget%sv.BLOCK:
        ap.error("Require a valid preview and a deadline divisible by the planner's action block")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in SOURCES:
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    protocol = "tworoom_recovery_delay" if args.rotation==90 else "tworoom_recovery_delay_moderate"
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
        started = time.perf_counter()
        try:
            result = trial(base,args,seed)
            write_json(part/"metrics.json",{**result,"seconds":time.perf_counter()-started})
            meta["status"] = "ok"
            print(seed,{m:{d:sum(v["success"]) for d,v in runs.items()} for m,runs in result["methods"].items()},flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__ == "__main__":
    main()
