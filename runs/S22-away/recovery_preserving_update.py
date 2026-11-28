"""Train the visual model on recoverable versus certified dead-end prefixes."""

import argparse
import copy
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
from tworoom_recovery import ROTATION, SEEDS, held_cases, training_set
from tworoom_recovery_suite import set_speed, transform
from visual_actuator_context import ActionAdapter, evidence, fit, prepare_starts
from visual_two_probe import choose, cutoff


@torch.no_grad()
def planner_prefixes(model, states, goals, horizons, args, seed):
    rng = torch.Generator(device=args.device).manual_seed(seed)
    output = {}
    for horizon in sorted(set(horizons)):
        if not 2 <= horizon <= sv.HORIZON:
            continue
        selected = [i for i,h in enumerate(horizons) if h==horizon]
        for start in range(0,len(selected),args.parallel):
            take = selected[start:start+args.parallel]
            pool = bridge.cem(model,states[take],goals[take],args.samples,args.rounds,rng,
                              horizon=horizon,return_elites=True)
            prefixes = sv.decode_actions(pool[:,:,0],model.mean,model.scale).cpu().numpy()
            output.update(zip(take,prefixes,strict=True))
    return output


def archive(base, stats, args, seed, updated=None):
    scenes, lengths = held_cases(seed, 64, (38., 77.), True, generation_start=90000 + 5000 * SEEDS.index(seed),
                                 gains=(None,), return_commands=True)
    rng = np.random.default_rng(seed + 5201)
    env = sv.make_env("tworoom")
    queries, indices = [], []
    calls = 0
    try:
        start_images = []
        for i in range(len(lengths)):
            bridge.initialize(env,scenes,i,"tworoom")
            start_images.append(sv.shown_frame(env).copy())
        starts = sv.encode(base,start_images,args.device)
        goals = sv.encode(base,scenes["frames"],args.device)
        horizons = [max(2,(length[0]+sv.BLOCK-1)//sv.BLOCK) for length in lengths]
        bank = {} if updated is None else planner_prefixes(updated,starts,goals,horizons,args,seed+4289)
        for i, paths in enumerate(scenes["witness_commands"]):
            path = np.asarray(paths[0], dtype=np.float32)
            horizon = horizons[i]
            if horizon > sv.HORIZON or len(path) <= sv.BLOCK:
                continue
            budget = horizon * sv.BLOCK
            bridge.initialize(env, scenes, i, "tworoom")
            initial = position(env)
            goal = scenes["goal"][i]
            bound = PlantBound.from_env(env)
            if updated is None:
                directions = (initial-goal,*rng.uniform(-1,1,(4,2)))
                options = [np.repeat((d/max(1.,float(np.max(abs(d)))))[None],sv.BLOCK,axis=0) for d in directions]
            else:
                options = bank[i]
            for first in options:
                bridge.initialize(env, scenes, i, "tworoom")
                done = bridge.step(env, first)
                calls += sv.BLOCK
                if done or bound.distance(position(env), goal) <= budget - sv.BLOCK + 1e-4:
                    continue
                witness = np.pad(path, ((0, sv.BUDGET//2 - len(path)), (0, 0)))
                replay_tail = witness[sv.BLOCK:].copy()
                noisy_tail = (replay_tail + rng.normal(0, .22, replay_tail.shape)).clip(-1, 1)
                tails = [replay_tail, noisy_tail]
                prefix_pairs = np.asarray([[np.concatenate((p, t)) for t in tails] for p in (path[:sv.BLOCK], first)])
                indices.append(i)
                queries.append((horizon, prefix_pairs))
                break
    finally:
        env.close()
    if len(queries) < 8:
        raise RuntimeError(f"Only {len(queries)} certified old-domain counterfactuals")
    start,goal = starts[indices],goals[indices]
    actions = torch.as_tensor(np.stack([x[1] for x in queries]), dtype=start.dtype, device=args.device)
    actions = ((actions-stats[0])/stats[1]).reshape(len(start), 4, sv.HORIZON, -1)
    horizons = torch.as_tensor([x[0]-1 for x in queries], device=args.device)
    return (start, goal, actions, horizons), calls


def gap(model, pairs, indices):
    start, goal, actions, horizon = (tensor[indices] for tensor in pairs)
    rollout = sv.rollout(model, start, actions)
    scores = (rollout[torch.arange(len(start),device=start.device), :, horizon] - goal[:, None]).square().mean(-1)
    best = scores.reshape(len(start), 2, 2).min(-1).values
    return best[:, 1] - best[:, 0]


def ranking_loss(stats, pairs, sign, args, seed):
    rng = torch.Generator(device=args.device).manual_seed(seed + 5291)
    identity = torch.eye(2, device=args.device)

    def loss(model):
        rows = torch.randint(len(sign), (args.pair_batch,), device=args.device, generator=rng)
        logits = gap(ActionAdapter(model, identity, stats), pairs, rows)
        return args.weight * torch.relu(args.margin - sign[rows] * logits).mean()

    return loss


def check_evaluation(o):
    if o["projection_errors"]:
        raise RuntimeError("A benchmark rollout violated the folded speed bound")
    return o


def trial(base, args, seed):
    records = training_set(seed)
    gain = ROTATION if args.degrees==90 else transform(args.degrees)
    physics = None if args.speed_multiplier==1 else lambda env: set_speed(env,args.speed_multiplier)
    generation_start = None if args.evaluation_seed_offset is None else args.evaluation_seed_offset+5000*SEEDS.index(seed)
    scenes, witness = held_cases(seed,args.trials,(38.,77.),True,budget=args.budget,gains=(None,gain),
                                 physics_by_gain=(None,physics),generation_start=generation_start)
    commands = torch.as_tensor(records["train_commands"], device=args.device)
    stats = commands.mean((0, 1)), commands.std((0, 1))
    memory = pc.record(base, stats, records, "train", None, args.device, "tworoom")
    fresh = pc.record(base,stats,records,"train",gain,args.device,"tworoom",physics=physics)
    held_old = pc.record(base, stats, records, "old_test", None, args.device, "tworoom")
    held_new = pc.record(base,stats,records,"old_test",gain,args.device,"tworoom",physics=physics)
    identity = torch.eye(2, device=args.device)
    frozen = ActionAdapter(base, identity, stats)
    step_seed = seed + 3189
    started = time.perf_counter()
    ft = copy.deepcopy(base)
    pc.train(ft,fresh,memory,"ft",args,step_seed)
    train_seconds = {"ft":time.perf_counter()-started}
    updated = ActionAdapter(ft, identity, stats)
    archive_start = time.perf_counter()
    pairs, annotation_calls = archive(base, stats, args, seed, updated if args.archive_source=="planner" else None)
    archive_seconds = time.perf_counter() - archive_start
    rows = torch.arange(len(pairs[0]), device=args.device)
    with torch.no_grad():
        reference_gap = gap(frozen, pairs, rows)
    fits = {"frozen":frozen,"ft":updated}
    for name in ("er", "mir", "mir_frozen_order", "mir_recovery"):
        model = copy.deepcopy(base)
        started = time.perf_counter()
        extra = None
        if name == "mir_frozen_order":
            label = torch.where(reference_gap >= 0, 1., -1.)
            extra = ranking_loss(stats, pairs, label, args, step_seed)
        elif name == "mir_recovery":
            extra = ranking_loss(stats, pairs, torch.ones_like(reference_gap), args, step_seed)
        pc.train(model, fresh, memory, name.split("_")[0], args, step_seed, additional_loss=extra)
        fits[name] = ActionAdapter(model, identity, stats)
        train_seconds[name] = time.perf_counter()-started
        print(seed, name, "trained", round(train_seconds[name],1), flush=True)
    started = time.perf_counter()
    adapted = fit(base, fresh, stats, step_seed, 180)
    train_seconds["adapter"] = time.perf_counter()-started
    states, actions = held_old
    models = [frozen, adapted]
    threshold = cutoff(evidence(models, states[:,0], states[:,1], actions[:,0]))
    methods = {}
    for name, model in fits.items():
        with torch.no_grad():
            pair_gap = gap(model,pairs,rows)
        methods[name] = {"old":check_evaluation(evaluate(base,[model],scenes,args,seed+19,args.budget,gain=None)),
                         "new":check_evaluation(evaluate(base,[model],scenes,args,seed+19,args.budget,gain=gain,physics=physics)),
                         "old_mse":pc.loss_on(model,held_old),"new_mse":pc.loss_on(model,held_new),
                         "correct_pairs":int((pair_gap>0).sum())}
    methods["adapter"] = {}
    for domain,physical_gain,config in (("old",None,None),("new",gain,physics)):
        shared = prepare_starts(base,models,scenes,args,seed+19,physical_gain,"planned",0,physics=config)
        _,_,before,after,_,commands,_ = shared
        route = choose(evidence(models,before,after,commands),threshold)
        methods["adapter"][domain] = check_evaluation(evaluate(base,models,scenes,args,seed+19,5,shared,
                                                              gain=physical_gain,route=route,physics=config))
    return {"methods":methods,"witness_lengths":witness,"pairs":len(rows),"train_seconds":train_seconds,
            "archive_seconds":archive_seconds,"branch_annotation_action_calls":annotation_calls,
            "archive_bytes":sum(x.numel()*x.element_size() for x in pairs),
            "replay_bytes":sum(x.numel()*x.element_size() for x in memory),"episodes":scenes["episode"].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--name",default="S19-tworoom-recovery-update")
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS[:2])
    parser.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--samples",type=int,default=128)
    parser.add_argument("--rounds",type=int,default=12)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--budget",type=int,default=30)
    parser.add_argument("--updates",type=int,default=90)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--pair-batch",type=int,default=4)
    parser.add_argument("--lr",type=float,default=.00035)
    parser.add_argument("--weight",type=float,default=.75)
    parser.add_argument("--margin",type=float,default=.008)
    parser.add_argument("--degrees",type=float,default=90.)
    parser.add_argument("--speed-multiplier",type=float,default=1.)
    parser.add_argument("--archive-source",choices=("away","planner"),default="away")
    parser.add_argument("--evaluation-seed-offset",type=int)
    args = parser.parse_args()
    args.task = "tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base = sv.load_model(args.bundle,args.task,args.device)
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    source_files = ("recovery_preserving_update.py","tworoom_certificate.py","tworoom_recovery.py","visual_two_probe.py",
                    "visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py","pusht_continual.py",
                    "pusht_data_bridge.py","pusht_witness.py","standard_visual.py","protection.py","propagation.py","run.py",
                    "tworoom_recovery_suite.py")
    sources = {}
    for name in source_files:
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    plan = "recovery_planner_archive" if args.evaluation_seed_offset is not None else "recovery_preserving_update"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        folder = root/str(seed)
        folder.mkdir()
        write_json(folder/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed})
        metadata = {"status":"running","sources":sources,"command":sys.argv,"torch":torch.__version__,
                    "started":datetime.now(timezone.utc).isoformat(),
                    "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(folder/"metadata.json",metadata)
        started = time.perf_counter()
        try:
            if args.device=="cuda":
                torch.cuda.reset_peak_memory_stats()
            result = trial(base,args,seed)
            elapsed = time.perf_counter()-started
            peak = torch.cuda.max_memory_allocated() if args.device=="cuda" else None
            write_json(folder/"metrics.json",{**result,"seconds":elapsed,"peak_cuda_bytes":peak})
            metadata["status"] = "ok"
            print(seed,{m:[sum(d[x]["success"]) for x in ("old","new")] for m,d in result["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            metadata.update(status="error",error=repr(error))
            raise
        finally:
            metadata["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(folder/"metadata.json",metadata)


if __name__ == "__main__":
    main()
