"""Compare replay and visual model selection under identical closed-loop budgets."""

import argparse
import copy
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
from unseen_actuator import SEEDS
from visual_actuator_context import ActionAdapter, calibrate, continue_from, evidence, prepare_starts


def configure_physics(task, strength=1.):
    if task == "pusht":
        from pymunk import Body, Vec2d

        def moving_surface(env):
            for shape in (*env.agent.shapes, *env.block.shapes):
                shape.friction = 0.9 * strength
                shape.elasticity = 0.65 * strength

            def velocity(body, gravity, damping, dt):
                Body.update_velocity(body, gravity + Vec2d(0, 3500 * strength), damping, dt)

            env.block.velocity_func = velocity

        return moving_surface

    def joint_damping(env):
        damping = env.env.physics.model.dof_damping
        damping[:] = 0.01 + 0.24 * strength

    return joint_damping


class ResidualDynamics(ActionAdapter):
    def __init__(self, base, stats, features, rank):
        super().__init__(base, torch.eye(2, device=stats[0].device), stats)
        self.correction = nn.Sequential(nn.Linear(3 * features, rank), nn.GELU(), nn.Linear(rank, features))
        self.correction.to(stats[0].device)
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def predict(self, observation, action):
        prior = self.base.predict(observation, action)
        change = self.correction(torch.cat((observation, action, prior), dim=-1))
        return prior + change


def fit_residual(base, stats, stock, seed, args, *, rollout):
    torch.manual_seed(seed)
    model = ResidualDynamics(base, stats, stock[0].shape[-1], args.rank)
    objective = pc.DynamicsLoss(model)
    optimizer = torch.optim.AdamW(model.correction.parameters(), lr=args.adapter_lr)
    rng = torch.Generator(device=args.device).manual_seed(seed)
    for _ in range(args.updates):
        index = torch.randint(len(stock[0]), (args.batch,), generator=rng, device=args.device)
        states, actions = (x[index] for x in stock)
        loss = objective(states, actions).mean()
        if rollout:
            forecast = sv.rollout(model, states[:, 0], actions[:, None])[:, 0]
            loss = 0.5 * (loss + (forecast - states[:, 1:]).square().mean())
        if not torch.isfinite(loss):
            raise FloatingPointError("Residual dynamics loss is nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.correction.parameters(), 1.)
        optimizer.step()
    return model.eval().requires_grad_(False)


def test_domain(base, models, scene, args, seed, thresholds, truth, physics):
    forecasts = list(models.values())
    commands, done, before, after, goal, normalized, _ = prepare_starts(
        base, forecasts, scene, args, seed, None, "planned", 0, physics=physics)
    score = evidence(forecasts, before, after, normalized).cpu().numpy()
    results = []
    for index in range(len(forecasts)):
        routes = np.full(len(commands), index)
        results.append(continue_from(base, forecasts, scene, args, seed, None, commands, done, goal, routes, physics=physics))
    outcomes = dict(zip(models, results))
    scores, selections = {}, {}
    rows = np.arange(len(commands))
    results = np.asarray(results)
    for i, name in enumerate(models):
        if name in thresholds:
            delta = score[:, 0] - score[:, i]
            chosen = (delta > thresholds[name]).astype(int)
            suffix = "" if name == "ft" else f"_{name}"
            outcomes[f"selected{suffix}"] = results[chosen * i, rows].tolist()
            outcomes[f"known_mode{suffix}"] = results[truth * i].tolist()
            scores[name], selections[name] = delta.tolist(), chosen.tolist()
    return {"methods": outcomes, "route": selections["ft"], "true_mode": truth,
            "additional_routes": selections, "score_difference": scores["ft"], "probe_success": int(sum(done))}


def trial(base, scene, records, args, seed):
    physics = configure_physics(args.task, args.strength)
    stats = tuple(torch.as_tensor(scene[k], device=args.device) for k in ("norm_mean", "norm_std"))
    identity = torch.eye(2, device=args.device)
    models = {"frozen": ActionAdapter(base, identity, stats)}
    started = time.perf_counter()
    memory = pc.record(base, stats, records, "memory", None, args.device, args.task)
    old_holdout = pc.record(base, stats, records, "old_test", None, args.device, args.task)
    groups = ("train_0", "train_1", "train_2") if args.residual else ("train_0",)
    observed = [pc.record(base, stats, records, group, None, args.device, args.task, physics=physics) for group in groups]
    fresh = tuple(torch.cat(column) for column in zip(*observed))
    new_holdout = pc.record(base, stats, records, "test_0", None, args.device, args.task, physics=physics)
    data_seconds = time.perf_counter() - started
    train = {"frozen": {"old_mse": pc.loss_on(base, old_holdout), "new_mse": pc.loss_on(base, new_holdout)}}
    for method in ("ft", "er", "mir"):
        model = copy.deepcopy(base)
        started = time.perf_counter()
        pc.train(model, fresh, memory, method, args, seed * 563)
        seconds = time.perf_counter() - started
        models[method] = ActionAdapter(model, identity, stats)
        train[method] = {"seconds": seconds, "old_mse": pc.loss_on(model, old_holdout),
                         "new_mse": pc.loss_on(model, new_holdout)}
    adapted = ["ft"]
    if args.residual:
        for name in ("residual", "residual_rollout"):
            started = time.perf_counter()
            model = fit_residual(base, stats, fresh, seed * 563, args, rollout=name.endswith("rollout"))
            seconds = time.perf_counter() - started
            models[name] = model
            adapted.append(name)
            train[name] = {"seconds": seconds, "old_mse": pc.loss_on(model, old_holdout), "new_mse": pc.loss_on(model, new_holdout),
                           "parameter_bytes": sum(v.numel() * v.element_size() for v in model.correction.parameters())}
    thresholds = {name: calibrate([models["frozen"], models[name]], old_holdout) for name in adapted}
    shifted, indices = pc.shifted_goals(scene, None, args.task, physics=physics)
    retained = sum(p.numel() * p.element_size() for module in (base.action_encoder, base.pred_proj)
                   for p in module.parameters())
    old = test_domain(base, models, scene, args, seed, thresholds, 0, None)
    new = test_domain(base, models, shifted, args, seed + 2563, thresholds, 1, physics)
    return {"old": old, "new": new, "new_scene_indices": indices, "threshold": thresholds["ft"], "thresholds": thresholds,
            "retained_parameters_bytes": retained, "training": train, "collection_seconds": data_seconds,
            "replay_bytes": sum(t.numel() * t.element_size() for t in memory)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sv.ENV_IDS, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--updates", type=int, default=140)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=.00035)
    parser.add_argument("--strength", type=float, default=1.)
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--adapter-lr", type=float, default=.002)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base = sv.load_model(args.bundle, args.task, args.device)
    root = Path("runs") / args.name
    root.mkdir(parents=True, exist_ok=False)
    sources = {}
    files = ("visual_matched_physics.py", "unseen_actuator.py", "visual_actuator_context.py", "visual_recovery_pipeline.py",
             "pusht_continual.py", "pusht_data_bridge.py", "pusht_witness.py", "standard_visual.py",
             "protection.py", "propagation.py", "run.py")
    for name in files:
        raw = Path(__file__).with_name(name).read_bytes()
        (root / name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    config_name = "visual_residual_physics" if args.residual else "visual_matched_physics"
    (root / "plan.md").write_bytes(Path(f"configs/{config_name}.md").read_bytes())
    for seed in args.seeds:
        folder = args.bundle / args.task
        evaluation, training = (folder / f"novel_{k}" / f"{seed}.npz" for k in ("eval", "train"))
        row = root / str(seed)
        row.mkdir()
        config = {k: v for k, v in vars(args).items() if k != "bundle"}
        write_json(row / "config.json", {**config, "seed": seed, "training_sha256": hashlib.sha256(training.read_bytes()).hexdigest(),
                                        "evaluation_sha256": hashlib.sha256(evaluation.read_bytes()).hexdigest()})
        metadata = {"status": "running", "sources": sources, "command": sys.argv, "torch": torch.__version__,
                    "started": datetime.now(timezone.utc).isoformat(),
                    "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU"}
        write_json(row / "metadata.json", metadata)
        start = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            scene = bridge.load_windows(evaluation)
            for k in ("episode", "start", "goal", "commands", "frames"):
                scene[k] = scene[k][:args.trials]
            result = trial(base, scene, pc.load(training), args, seed)
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
            write_json(row / "metrics.json", {**result, "seconds": elapsed, "peak_cuda_bytes": peak})
            metadata["status"] = "ok"
            print(seed, {d: {m: sum(x) for m, x in result[d]["methods"].items()} for d in ("old", "new")},
                  round(elapsed, 1), flush=True)
        except Exception as error:
            metadata.update(status="error", error=repr(error))
            raise
        finally:
            metadata["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(row / "metadata.json", metadata)


if __name__ == "__main__":
    main()
