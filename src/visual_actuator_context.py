"""Test small actuator adaptations with image-only identification at deployment."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from visual_recovery_pipeline import REACHER_DRIFT, SEEDS


class ActionAdapter(nn.Module):
    def __init__(self, base, matrix, stats):
        super().__init__()
        self.base = base
        self.matrix = matrix
        self.mean, self.scale = stats

    def action_encoder(self, normalized):
        raw = normalized.reshape(*normalized.shape[:-1], sv.BLOCK, 2) * self.scale + self.mean
        real = (raw.clamp(-1., 1.) @ self.matrix.T).clamp(-1., 1.)
        return self.base.action_encoder(((real - self.mean) / self.scale).flatten(-2))

    def predict(self, observation, action):
        return self.base.predict(observation, action)


def fit(base, stock, stats, seed, steps):
    transform = nn.Parameter(torch.eye(2, device=stock[0].device))
    model = ActionAdapter(base, transform, stats)
    objective = pc.DynamicsLoss(model)
    optimizer = torch.optim.Adam((transform,), lr=.035)
    rng = torch.Generator(device=transform.device).manual_seed(seed)
    for _ in range(steps):
        row = torch.randint(len(stock[0]), (32,), generator=rng, device=transform.device)
        value = objective(*(x[row] for x in stock)).mean()
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        with torch.no_grad():
            transform.clamp_(-1.7, 1.7)
    return ActionAdapter(base, transform.detach(), stats)


@torch.no_grad()
def evidence(models, before, after, normalized):
    costs = []
    for model in models:
        prediction = sv.rollout(model, before, normalized[:, None, None])[:, 0, 0]
        costs.append((prediction - after).square().mean(-1))
    return torch.stack(costs, dim=-1)


def calibrate(models, observations):
    state, commands = observations
    result = evidence(models, state[:, 0], state[:, 1], commands[:, 0])
    score = result[:, 0] - result[:, 1:].min(-1).values
    sorted_score = score.sort().values
    rank = min(len(score), int(np.ceil((len(score) + 1) * .95)))
    return max(0., float(sorted_score[rank-1]))


def candidate_probe(models, before, goal, plans, seed, strategy, tolerance):
    rng = torch.Generator(device=before.device).manual_seed(seed + 515911)
    n, horizon, steps, width = plans.shape
    probes, suffixes = 12, 6
    perturb = torch.randn((n, probes, steps, width), generator=rng, device=before.device) * .32
    perturb[:, 0] = 0
    first = plans[:, :1] + perturb
    responses = torch.stack([sv.rollout(m, before, first.flatten(-2)[:, :, None])[:, :, 0] for m in models])
    differences = [(responses[i] - responses[j]).square().mean(-1)
                   for i in range(len(models)) for j in range(i)]
    information = torch.stack(differences).mean(0)
    alternatives = torch.randn((n, suffixes, horizon - 1, steps, width), generator=rng, device=before.device) * .28
    alternatives[:, 0] = 0
    tails = plans[:, None, 1:] + alternatives
    joint = torch.cat((first[:, :, None, None].expand(-1, -1, suffixes, 1, -1, -1),
                       tails[:, None].expand(-1, probes, -1, -1, -1, -1)), dim=3)
    joint = joint.reshape(n, probes * suffixes, horizon, steps * width)
    costs = []
    for model in models:
        final = sv.rollout(model, before, joint)[:, :, -1]
        cost = (final - goal[:, None]).square().mean(-1).reshape(n, probes, suffixes).min(-1).values
        costs.append(cost)
    costs = torch.stack(costs)
    baseline = costs[:, :, :1]
    permitted = (costs <= 1.12 * baseline + tolerance).all(dim=0)
    score = information if strategy == "information" else information.masked_fill(~permitted, -torch.inf)
    selection = score.argmax(dim=-1)
    selected = first[torch.arange(n, device=before.device), selection]
    return selected, {"changed_probe": int((selection != 0).sum()), "avg_candidates_allowed": float(permitted.float().sum(-1).mean()),
                      "information_ratio": float((information.gather(1, selection[:, None]).mean() /
                                                  information[:, 0].mean().clamp_min(1e-9)))}


@torch.no_grad()
def prepare_starts(base, models, data, args, seed, gain, probe, tolerance, *, physics=None):
    nominal = models[0]
    count = len(data["episode"])
    envs = [sv.make_env(args.task) for _ in range(count)]
    try:
        for i, env in enumerate(envs):
            bridge.initialize(env, data, i, args.task, physics=physics)
        before = sv.encode(base, [sv.shown_frame(env) for env in envs], args.device)
        goal = sv.encode(base, data["frames"], args.device)
        rng = torch.Generator(device=args.device).manual_seed(seed)
        planned = torch.cat([bridge.cem(nominal, x, g, args.samples, args.rounds, rng)
                             for x, g in zip(before.split(args.parallel), goal.split(args.parallel))])
        initial = planned[:, 0]
        probe_metrics = {}
        if probe != "planned":
            initial, probe_metrics = candidate_probe(models, before, goal, planned, seed, probe, tolerance)
        command = sv.decode_actions(initial, nominal.mean, nominal.scale)
        done = [bridge.step(e, a, gain) for e, a in zip(envs, command.cpu().numpy())]
        states = sv.encode(base, [sv.shown_frame(env) for env in envs], args.device)
        normalized = ((command - nominal.mean) / nominal.scale).flatten(1)
        return command.cpu().numpy(), done, before, states, goal, normalized, probe_metrics
    finally:
        for env in envs:
            env.close()


@torch.no_grad()
def continue_from(base, models, data, args, seed, gain, commands, finished, goal, route, *, physics=None):
    count = len(route)
    envs = [sv.make_env(args.task) for _ in range(count)]
    completed = list(finished)
    try:
        for i, env in enumerate(envs):
            bridge.initialize(env, data, i, args.task, physics=physics)
            condition = bridge.step(env, commands[i], gain)
            if condition != bool(finished[i]):
                raise RuntimeError("Shared RGB probe could not be replayed")
        for t, length in ((5,25),(30,20)):
            obs = sv.encode(base, [sv.shown_frame(env) for env in envs], args.device)
            for label, model in enumerate(models):
                idx = np.flatnonzero(route == label)
                if len(idx) == 0:
                    continue
                group = np.array_split(idx, (len(idx) + args.parallel - 1) // args.parallel)
                for batch in group:
                    h = length // sv.BLOCK
                    histories = [torch.randn((args.rounds, args.samples, h, sv.BLOCK, 2),
                                             generator=torch.Generator(device=args.device).manual_seed(
                                                 seed * 5167 + t * 7181 + int(i)), device=args.device) for i in batch]
                    chosen = bridge.cem(model, obs[batch], goal[batch], args.samples, args.rounds, None,
                                        horizon=h, draws=torch.stack(histories, dim=1))
                    raw = sv.decode_actions(chosen, model.mean, model.scale).flatten(1, 2).cpu().numpy()
                    for i, action in zip(batch, raw):
                        if not completed[i]:
                            completed[i] = bridge.step(envs[i], action, gain)
        return [int(b) for b in completed]
    finally:
        for env in envs:
            env.close()


def control(base, models, data, args, seed, gain, truth, threshold, probe="planned", tolerance=0., *, extra_models=None):
    command, done, before, after, goal, normalized, probe_metrics = prepare_starts(
        base, models, data, args, seed, gain, probe, tolerance)
    scores = evidence(models, before, after, normalized)
    candidate = scores[:, 1:].argmin(-1) + 1
    improvement = scores[:, 0] - scores.gather(1, candidate[:, None])[:, 0]
    prediction = torch.where(improvement > threshold, candidate, 0).cpu().numpy()
    methods = {"nominal": np.zeros(len(command), dtype=int), "latest": np.full(len(command), len(models) - 1),
               "inferred": prediction, "identified": np.full(len(command), truth)}
    planners = list(models)
    for name, model in (extra_models or {}).items():
        if name in methods:
            raise ValueError(f"Duplicate control method {name}")
        methods[name] = np.full(len(command), len(planners))
        planners.append(model)
    finished = np.zeros((len(command), len(planners)), dtype=np.int8)
    for label in np.unique(np.concatenate(tuple(methods.values()))):
        route = np.full(len(command), label)
        finished[:, label] = continue_from(base, planners, data, args, seed, gain, command, done, goal, route)
    return {"methods": {name: finished[np.arange(len(command)), selection].tolist()
                        for name, selection in methods.items()},
            "selected": prediction.tolist(), "source_index": truth, "probe_success": sum(done), "probe_metrics": probe_metrics}


def run(base, args, scene, training, seed):
    stats = tuple(torch.as_tensor(scene[k], device=args.device) for k in ("norm_mean", "norm_std"))
    drift = pc.DRIFT if args.task == "pusht" else REACHER_DRIFT
    models = [ActionAdapter(base, torch.eye(2, device=args.device), stats)]
    fitted = []
    begin = time.perf_counter()
    for i, gain in enumerate(drift):
        stock = pc.record(base, stats, training, f"train_{i}", gain, args.device, args.task)
        held = pc.record(base, stats, training, f"test_{i}", gain, args.device, args.task)
        fitted_model = fit(base, stock, stats, seed * 733 + i, args.steps)
        models.append(fitted_model)
        fitted.append({"held_mse_before": pc.loss_on(models[0], held), "held_mse_after": pc.loss_on(fitted_model, held),
                       "matrix": fitted_model.matrix.cpu().tolist()})
    old = pc.record(base, stats, training, "old_test", pc.NOMINAL, args.device, args.task)
    tolerance = calibrate(models, old)
    fit_seconds = time.perf_counter() - begin
    final_gain = np.asarray(drift[-1], dtype=np.float32)
    new, indices = pc.shifted_goals(scene, final_gain, args.task)
    old_tests = control(base, models, scene, args, seed, None, 0, tolerance)
    new_tests = control(base, models, new, args, seed + 2563, final_gain, len(models) - 1, tolerance)
    extra = {}
    if args.probe_comparison:
        score = evidence(models, old[0][:, 0], old[0][:, 1], old[1][:, 0])
        reserve = float(score[:, 0].median())
        for probe in ("information", "guarded"):
            t0 = time.perf_counter()
            extra[probe] = {"old": control(base, models, scene, args, seed, None, 0, tolerance, probe, reserve),
                            "new": control(base, models, new, args, seed + 2563, final_gain, len(models) - 1,
                                           tolerance, probe, reserve), "seconds": time.perf_counter() - t0}
    return {"old": old_tests, "new": new_tests, "calibration_threshold": tolerance, "training": fitted, "probe_variants": extra,
            "training_seconds": fit_seconds, "new_scene_indices": indices,
            "adapter_bytes": sum(m.matrix.numel() * m.matrix.element_size() for m in models)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sv.ENV_IDS)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--probe-comparison", action="store_true")
    parser.add_argument("--dataset-prefix", default="pipeline")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = sv.load_model(args.bundle, args.task, args.device)
    name = Path("runs") / args.name
    name.mkdir(parents=True, exist_ok=False)
    sources = {}
    source_names = ("visual_actuator_context.py", "visual_recovery_pipeline.py", "pusht_continual.py", "pusht_data_bridge.py",
                    "pusht_witness.py", "standard_visual.py", "reacher_lance_windows.py", "protection.py", "propagation.py", "run.py")
    for file in source_names:
        data = Path(__file__).with_name(file).read_bytes()
        (name / file).write_bytes(data)
        sources[file] = hashlib.sha256(data).hexdigest()
    plan = "visual_active_recovery" if args.probe_comparison else "visual_actuator_context"
    (name / "plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        base = args.bundle / args.task
        evaluation = base / f"{args.dataset_prefix}_eval" / f"{seed}.npz"
        learning = base / f"{args.dataset_prefix}_train" / f"{seed}.npz"
        scene = bridge.load_windows(evaluation)
        for k in ("episode", "start", "goal", "commands", "frames"):
            scene[k] = scene[k][:args.trials]
        part = name / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "task": args.task, "samples": args.samples, "rounds": args.rounds,
                                         "training_steps": args.steps, "n": args.trials,
                                         "training_sha256": hashlib.sha256(learning.read_bytes()).hexdigest(),
                                         "evaluation_sha256": hashlib.sha256(evaluation.read_bytes()).hexdigest()})
        meta = {"status": "running", "sources": sources, "command": sys.argv,
                "started": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU"}
        write_json(part / "metadata.json", meta)
        start = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            result = run(model, args, scene, pc.load(learning), seed)
            elapsed = time.perf_counter() - start
            write_json(part / "metrics.json", {**result, "seconds": elapsed,
                                              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
            meta["status"] = "ok"
            print(seed, {d: {m: sum(w) for m,w in result[d]["methods"].items()} for d in ("old", "new")}, round(elapsed, 1), flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
