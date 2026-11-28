"""Test whether verified old trajectories can repair a visual PushT update."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

from protection import project
import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv


SEEDS = (1801, 1811, 1823, 1831)
LIMIT = 12
TOLERANCE = .015


def parameters(model):
    return tuple((*model.action_encoder.parameters(), *model.pred_proj.parameters()))


def flatten(values):
    return torch.cat([v.detach().reshape(-1) for v in values])


@torch.no_grad()
def assign(model, vector):
    fields = parameters(model)
    for field, data in zip(fields, vector.split([v.numel() for v in fields])):
        field.copy_(data.reshape(field.shape))


def gaps(model, start, goals, actions):
    end = sv.rollout(model, start, actions)[:, :, -1]
    cost = (end - goals[:, None]).square().mean(dim=-1)
    return cost[:, 1] - cost[:, 0]


@torch.no_grad()
def witnesses(base, ft, source, stats, args, seed, task=bridge.TASK):
    count = min(args.anchors, len(source["memory_episode"]))
    archive = {k: source[f"memory_{k}"][:count] for k in ("episode", "start", "goal", "commands")}
    archive["goal"] = archive["goal"].copy()
    env = sv.make_env(task)
    prior, goals, starts, eligible = [], [], [], []
    diagnostics = {"memory_checked": count, "positive_executions": 0, "challenger_executions": 0, "pairs": 0}
    try:
        for i, commands in enumerate(archive["commands"]):
            bridge.initialize(env, archive, i, task, training=True)
            start = sv.observation(env, task)
            image = sv.shown_frame(env)
            for a in commands:
                env.step(a)
            target = sv.observation(env, task)
            if bridge.reached(env, task, start, target):
                continue
            picture = sv.shown_frame(env)
            archive["goal"][i] = target
            bridge.initialize(env, archive, i, task)
            diagnostics["positive_executions"] += 1
            if bridge.step(env, commands):
                starts.append(image)
                goals.append(picture)
                eligible.append(i)
                prior.append(commands)
        if not eligible:
            raise RuntimeError("No verified, nontrivial memory trajectory")
        source_observation = sv.encode(base, starts, args.device)
        target = sv.encode(base, goals, args.device)
        planned = []
        rng = torch.Generator(device=args.device).manual_seed(seed * 191 + 4222)
        horizon = len(prior[0]) // sv.BLOCK
        for x, y in zip(source_observation.split(args.parallel), target.split(args.parallel)):
            p = bridge.cem(ft, x, y, args.samples, min(12, args.rounds), rng, horizon=horizon)
            planned.append(sv.decode_actions(p, *stats))
        proposal = torch.cat(planned).flatten(1, 2)
        negative = []
        for i, choices in zip(eligible, proposal.cpu().numpy()):
            bridge.initialize(env, archive, i, task)
            diagnostics["challenger_executions"] += 1
            negative.append(not bridge.step(env, choices))
        true = torch.as_tensor(np.stack(prior), device=args.device)
        pairs = torch.stack((true, proposal), dim=1)
        normalized = ((pairs - stats[0]) / stats[1]).reshape(len(pairs), 2, horizon, -1)
        original = gaps(base, source_observation, target, normalized)
        changed = gaps(ft, source_observation, target, normalized)
        active = torch.as_tensor(negative, device=args.device) & (original > 0)
        diagnostics["pairs"] = int(active.sum())
        diagnostics["raw_order_reversed"] = int((active & (changed < 0)).sum())
        return (source_observation[active], target[active], normalized[active], original[active], changed[active]), diagnostics
    finally:
        env.close()


def correction(ft, old, evidence, cal, seed, *, random=False):
    model = copy.deepcopy(ft)
    fields = parameters(model)
    start = flatten(fields)
    baseline = pc.loss_on(model, cal)
    obs, goals, actions, old_gap, _ = evidence
    log = {"anchors": len(obs), "calibration_mse": baseline, "active_before": 0, "active_after": 0,
           "relative_correction": 0.0}
    if not len(obs):
        return model, log
    if random:
        rng = torch.Generator(device=obs.device).manual_seed(seed)
        indices = torch.randperm(len(obs), device=obs.device, generator=rng)[:LIMIT]
    else:
        with torch.no_grad():
            threat = gaps(model, obs, goals, actions) - .18 * old_gap
        indices = threat.argsort()[:LIMIT]
    obs, goals, actions, minimum = obs[indices], goals[indices], actions[indices], .18 * old_gap[indices]
    for field in fields:
        field.requires_grad_(True)
    margins = gaps(model, obs, goals, actions)
    active = (margins.detach() < minimum).sum().item()
    log.update(active_before=active, active_after=active)
    if not active:
        model.requires_grad_(False)
        return model, log
    rows = torch.stack([flatten(torch.autograd.grad(value, fields, retain_graph=i < len(margins) - 1))
                        for i, value in enumerate(margins)])
    calibration = pc.DynamicsLoss(model)(*cal).mean()
    error_row = flatten(torch.autograd.grad(calibration, fields))
    rhs = torch.cat((minimum - margins.detach(), margins.new_tensor([-TOLERANCE * baseline])))
    direction, residual = project(torch.zeros_like(start), torch.cat((rows, -error_row[None])), rhs)
    log["affine_residual"] = residual
    radius = max(1e-9, float(torch.linalg.vector_norm(start - flatten(parameters(old)))))
    length = float(torch.linalg.vector_norm(direction))
    direction = direction * min(1.0, .65 * radius / max(1e-9, length))
    best = (active, float(torch.relu(minimum - margins.detach()).sum()))
    selected = start
    model.requires_grad_(False)
    with torch.no_grad():
        for scale in (.25, .5, .75, 1.):
            candidate = start + scale * direction
            assign(model, candidate)
            error = pc.loss_on(model, cal)
            gap = gaps(model, obs, goals, actions)
            metric = (int((gap < minimum).sum()), float(torch.relu(minimum - gap).sum()))
            if error <= baseline * (1 + TOLERANCE) and metric < best:
                selected, best = candidate, metric
                log.update(calibration_mse=error, active_after=metric[0],
                           relative_correction=scale * float(torch.linalg.vector_norm(direction)) / radius)
    assign(model, selected)
    return model, log


@torch.no_grad()
def matched(base, ft, target, cal):
    comparison = copy.deepcopy(ft)
    before = flatten(parameters(base))
    after = flatten(parameters(ft))
    for scale in np.linspace(0., 1., 31):
        assign(comparison, torch.lerp(before, after, float(scale)))
        score = pc.loss_on(comparison, cal)
        if score <= target * (1 + TOLERANCE):
            return comparison, float(scale), score
    return comparison, 1., pc.loss_on(comparison, cal)


def trial(base, evaluation, records, args, seed):
    stats, arms, phases, memory, old, final_data = pc.fit_models(base, evaluation, records, seed, args, ("ft", "er", "mir"))
    cut = len(final_data[0]) // 2
    calibration = tuple(x[:cut] for x in final_data)
    final_held = tuple(x[cut:] for x in final_data)
    method_start = time.perf_counter()
    evidence, archive = witnesses(base, arms["ft"], records, stats, args, seed)
    repairs = {}
    arms["repair"], repairs["repair"] = correction(arms["ft"], base, evidence, calibration, seed)
    arms["random_repair"], repairs["random_repair"] = correction(arms["ft"], base, evidence, calibration, seed, random=True)
    arms["shrink"], scale, loss = matched(base, arms["ft"], repairs["repair"]["calibration_mse"], calibration)
    method_seconds = time.perf_counter() - method_start
    new, keep = pc.shifted_goals(evaluation, pc.DRIFT[-1])
    reports = {}
    for method, model in {"frozen": base, **arms}.items():
        reports[method] = {"old": bridge.evaluate(model, evaluation, args, seed, sv.HORIZON),
                           "new": bridge.evaluate(model, new, args, seed + 32603, sv.HORIZON, gain=np.asarray(pc.DRIFT[-1])),
                           "old_mse": pc.loss_on(model, old), "new_mse": pc.loss_on(model, final_held)}
    return {"methods": reports, "repair": repairs, "archive": archive, "method_seconds": method_seconds,
            "calibration_matched_scale": scale, "calibration_matched_loss": loss, "training": phases,
            "old_memory_bytes": sum(x.nelement() * x.element_size() for x in memory), "new_scene_indices": keep,
            "old_episodes": evaluation["episode"].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--name", default="S04-pusht-witness")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--anchors", type=int, default=64)
    parser.add_argument("--updates", type=int, default=140)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=.00035)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    root = Path("runs") / args.name
    root.mkdir(parents=True, exist_ok=False)
    fingerprints = {}
    for name in ("pusht_witness.py", "pusht_continual.py", "pusht_data_bridge.py", "pusht_lance_windows.py",
                 "pusht_adaptation_windows.py", "standard_visual.py", "protection.py", "propagation.py", "run.py"):
        content = Path(__file__).with_name(name).read_bytes()
        (root / name).write_bytes(content)
        fingerprints[name] = hashlib.sha256(content).hexdigest()
    (root / "plan.md").write_bytes(Path("configs/pusht_witness.md").read_bytes())
    model = sv.load_model(args.bundle, bridge.TASK, args.device)
    package = args.bundle / bridge.TASK
    for seed in args.seeds:
        scene_file = package / "witness_eval" / f"{seed}.npz"
        source_file = package / "witness_train" / f"{seed}.npz"
        scene = bridge.load_windows(scene_file)
        for k in ("episode", "step", "start", "goal", "commands", "frames"):
            scene[k] = scene[k][:args.trials]
        output = root / str(seed)
        output.mkdir()
        write_json(output / "config.json", {"seed": seed, "tolerance": TOLERANCE, "constraint_limit": LIMIT,
                                           "updates": args.updates, "batch": args.batch, "lr": args.lr,
                                           "archive_count": args.anchors, "test_count": args.trials, "drift": pc.DRIFT,
                                           "rounds": args.rounds, "samples": args.samples,
                                           "eval_sha256": hashlib.sha256(scene_file.read_bytes()).hexdigest(),
                                           "train_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest()})
        meta = {"sources": fingerprints, "status": "running", "started": datetime.now(timezone.utc).isoformat(),
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                "torch": torch.__version__, "command": sys.argv}
        write_json(output / "metadata.json", meta)
        start = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            report = trial(model, scene, pc.load(source_file), args, seed)
            seconds = time.perf_counter() - start
            write_json(output / "metrics.json", {**report, "seconds": seconds,
                                                "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
            meta["status"] = "ok"
            print(seed, report["archive"], {k: [sum(r[d]["outcomes"]) for d in ("old", "new")]
                                           for k, r in report["methods"].items()}, round(seconds,2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(output / "metadata.json", meta)


if __name__ == "__main__":
    main()
