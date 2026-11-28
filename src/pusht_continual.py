"""Continual visual PushT with hidden gain changes and matched replay baselines."""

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
from torch.func import functional_call

import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv


SEEDS = (1621, 1627, 1637, 1657, 1663, 1667, 1669, 1693)
DRIFT = ((.35, .75), (1.30, .40), (.40, 1.30))
NOMINAL = (1., 1.)
METHODS = ("ft", "er", "mir", "in_domain")


def load(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def record(model, stats, records, group, gain, device, task=bridge.TASK, *, physics=None):
    prefix = group + "_"
    data = {k.removeprefix(prefix): v for k, v in records.items() if k.startswith(prefix)}
    env = sv.make_env(task)
    gain = None if gain is None else np.asarray(gain, dtype=np.float32)
    encoded, frames = [], []
    try:
        for i, path in enumerate(data["commands"]):
            bridge.initialize(env, data, i, task, training=True, physics=physics)
            frames.append(sv.shown_frame(env))
            for j, action in enumerate(path, start=1):
                env.step(bridge.apply_gain(action, gain))
                if j % sv.BLOCK == 0:
                    frames.append(sv.shown_frame(env))
            if len(frames) >= 60:
                encoded.append(sv.encode(model, frames, device))
                frames.clear()
        if frames:
            encoded.append(sv.encode(model, frames, device))
    finally:
        env.close()
    n, steps, _ = data["commands"].shape
    latent = torch.cat(encoded).reshape(n, steps // sv.BLOCK + 1, -1)
    commanded = torch.as_tensor(data["commands"], device=device, dtype=torch.float32)
    normalized = ((commanded - stats[0]) / stats[1]).reshape(n, steps // sv.BLOCK, -1)
    return latent, normalized


class DynamicsLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, states, controls):
        move = self.model.action_encoder(controls)
        first = self.model.predict(states[:, :3], move[:, :3])
        last = self.model.predict(states[:, 1:4], move[:, 1:])[:, -1:]
        return (torch.cat((first, last), dim=1) - states[:, 1:]).square().mean(dim=(1, 2))


@torch.no_grad()
def loss_on(model, data):
    return float(DynamicsLoss(model)(*data).mean())


def train(model, fresh, memory, method, args, seed, *, additional_loss=None):
    criterion = DynamicsLoss(model)
    model.action_encoder.requires_grad_(True)
    model.pred_proj.requires_grad_(True)
    params = {name: p for name, p in criterion.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    train_rng = torch.Generator(device=args.device).manual_seed(seed)
    replay_rng = torch.Generator(device=args.device).manual_seed(seed + 931)
    for _ in range(args.updates):
        ids = torch.randint(len(fresh[0]), (args.batch,), generator=train_rng, device=args.device)
        loss = criterion(*(x[ids] for x in fresh)).mean()
        if method in ("er", "mir"):
            order = torch.randperm(len(memory[0]), generator=replay_rng, device=args.device)
            if method == "mir":
                gradients = torch.autograd.grad(loss, tuple(params.values()), retain_graph=True)
                probe = order[:min(64, len(order))]
                candidates = tuple(x[probe] for x in memory)
                trial = {name: p - args.lr * g for (name, p), g in zip(params.items(), gradients)}
                with torch.no_grad():
                    increase = functional_call(criterion, trial, candidates) - criterion(*candidates)
                order = probe[increase.topk(min(args.batch,len(probe))).indices]
            loss = loss + .5 * criterion(*(x[order[:args.batch]] for x in memory)).mean()
        if additional_loss is not None:
            loss = loss + additional_loss(model)
        if not torch.isfinite(loss):
            raise FloatingPointError("Adaptation loss is nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.)
        optimizer.step()
    model.requires_grad_(False)


def shifted_goals(data, gain, task=bridge.TASK, *, physics=None):
    include, goals, images = [], [], []
    env = sv.make_env(task)
    gain = None if gain is None else np.asarray(gain, dtype=np.float32)
    try:
        for i, commands in enumerate(data["commands"]):
            bridge.initialize(env, data, i, task, training=True, physics=physics)
            start = sv.observation(env, task)
            for action in commands:
                env.step(bridge.apply_gain(action, gain))
            target = sv.observation(env, task)
            if bridge.reached(env, task, start, target):
                continue
            image = sv.shown_frame(env)
            again = {**data, "goal": data["goal"].copy()}
            again["goal"][i] = target
            bridge.initialize(env, again, i, task, physics=physics)
            if bridge.step(env, commands, gain):
                include.append(i)
                goals.append(target)
                images.append(image)
    finally:
        env.close()
    if not include:
        raise RuntimeError("No nontrivial new scene has a physical witness")
    return {**data, "episode": data["episode"][include], "start": data["start"][include],
            "goal": np.stack(goals), "frames": images}, include


def fit_models(base, evaluation, records, seed, args, methods=METHODS):
    stats = tuple(torch.as_tensor(evaluation[k], device=args.device) for k in ("norm_mean", "norm_std"))
    models = {m: copy.deepcopy(base) for m in methods}
    phases = {m: [] for m in ("frozen", *methods)}
    memory = record(base, stats, records, "memory", NOMINAL, args.device)
    old = record(base, stats, records, "old_test", NOMINAL, args.device)
    for phase, gain in enumerate(DRIFT):
        fresh = record(base, stats, records, f"train_{phase}", gain, args.device)
        nominal = record(base, stats, records, f"train_{phase}", NOMINAL, args.device) if "in_domain" in methods else None
        test = record(base, stats, records, f"test_{phase}", gain, args.device)
        phases["frozen"].append({"new_mse": loss_on(base, test), "old_mse": loss_on(base, old)})
        for method, model in models.items():
            started = time.perf_counter()
            train(model, nominal if method == "in_domain" else fresh, memory, method, args, seed * 563 + phase)
            phases[method].append({"new_mse": loss_on(model, test), "old_mse": loss_on(model, old),
                                   "seconds": time.perf_counter() - started})
    return stats, models, phases, memory, old, test


def run(base, evaluation, records, seed, args):
    _, models, phases, memory, _, _ = fit_models(base, evaluation, records, seed, args)
    new_scenes, selected = shifted_goals(evaluation, DRIFT[-1])
    outputs = {}
    for method, model in {"frozen": base, **models}.items():
        old_goals = bridge.evaluate(model, evaluation, args, seed, sv.HORIZON)
        new_goals = bridge.evaluate(model, new_scenes, args, seed + 32603, sv.HORIZON, gain=np.asarray(DRIFT[-1]))
        outputs[method] = {"old": old_goals, "new": new_goals, "phases": phases[method]}
    takeover = {
        "ft_then_frozen": bridge.evaluate(models["ft"], evaluation, args, seed, sv.HORIZON, continuation=base),
        "frozen_then_ft": bridge.evaluate(base, evaluation, args, seed, sv.HORIZON, continuation=models["ft"]),
    }
    return {"methods": outputs, "takeover": takeover, "new_scene_indices": selected,
            "episodes": evaluation["episode"].tolist(),
            "old_memory_bytes": sum(x.nelement() * x.element_size() for x in memory)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--name", default="S03-pusht-continual")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--updates", type=int, default=140)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=.00035)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    folder = Path("runs") / args.name
    folder.mkdir(parents=True, exist_ok=False)
    source = {}
    for name in ("pusht_continual.py", "pusht_lance_windows.py", "pusht_adaptation_windows.py",
                 "pusht_data_bridge.py", "standard_visual.py", "run.py"):
        data = Path(__file__).with_name(name).read_bytes()
        (folder / name).write_bytes(data)
        source[name] = hashlib.sha256(data).hexdigest()
    (folder / "plan.md").write_bytes(Path("configs/pusht_continual.md").read_bytes())
    model = sv.load_model(args.bundle, bridge.TASK, args.device)
    for seed in args.seeds:
        base = args.bundle / bridge.TASK
        evaluation_file = base / "continual_eval" / f"{seed}.npz"
        training_file = base / "continual_train" / f"{seed}.npz"
        evaluation = bridge.load_windows(evaluation_file)
        for key in ("episode", "step", "start", "goal", "commands", "frames"):
            evaluation[key] = evaluation[key][:args.trials]
        part = folder / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "updates_per_phase": args.updates, "old_goals": args.trials,
                                         "drift": DRIFT, "mpc_samples": args.samples, "mpc_rounds": args.rounds,
                                         "lr": args.lr, "batch": args.batch, "parallel": args.parallel,
                                         "train_sha256": hashlib.sha256(training_file.read_bytes()).hexdigest(),
                                         "eval_sha256": hashlib.sha256(evaluation_file.read_bytes()).hexdigest()})
        meta = {"sources": source, "status": "running", "started": datetime.now(timezone.utc).isoformat(),
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                "torch": torch.__version__, "command": sys.argv}
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            output = run(model, evaluation, load(training_file), seed, args)
            elapsed = time.perf_counter() - started
            write_json(part / "metrics.json", {**output, "seconds": elapsed,
                                              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
            meta["status"] = "ok"
            print(seed, {m: [sum(r[k]["outcomes"]) for k in ("old", "new")] for m, r in output["methods"].items()},
                  round(elapsed, 2), flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
