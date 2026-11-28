"""Evaluate recovery from an incorrect initial dynamics choice using another RGB transition."""

import argparse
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
from unseen_actuator import SEEDS
from visual_actuator_context import ActionAdapter, evidence, fit, prepare_starts
from visual_recovery_pipeline import REACHER_DRIFT


def choose(costs, threshold):
    best, label = costs[:, 1:].min(-1)
    return torch.where(costs[:, 0] - best > threshold, label + 1, 0).cpu().numpy()


def cutoff(costs):
    advantage = (costs[:, 0] - costs[:, 1:].min(-1).values).sort().values
    rank = min(len(advantage), int(np.ceil(.95 * (len(advantage) + 1))))
    return max(0., float(advantage[rank - 1]))


def thresholds(models, old):
    states, command = old
    first = evidence(models, states[:, 0], states[:, 1], command[:, 0])
    second = evidence(models, states[:, 1], states[:, 2], command[:, 1])
    return cutoff(first), cutoff(first + second)


@torch.no_grad()
def plan(models, start, goal, route, args, seed, step, horizon):
    normalized = start.new_empty((len(start), horizon, sv.BLOCK, 2))
    for label in np.unique(route):
        indices = np.flatnonzero(route == label)
        for batch in np.array_split(indices, (len(indices) + args.parallel - 1) // args.parallel):
            noise = [torch.randn((args.rounds, args.samples, horizon, sv.BLOCK, 2), device=args.device,
                                 generator=torch.Generator(device=args.device).manual_seed(seed * 5167 + step * 7181 + int(i)))
                     for i in batch]
            normalized[batch] = bridge.cem(models[label], start[batch], goal[batch], args.samples, args.rounds, None,
                                           horizon=horizon, draws=torch.stack(noise, dim=1))
    return sv.decode_actions(normalized, models[0].mean, models[0].scale)


def replay(envs, data, args, actions, gain):
    results = []
    for i, (env, action) in enumerate(zip(envs, actions)):
        bridge.initialize(env, data, i, args.task)
        results.append(bridge.step(env, action, gain))
    return results


def evaluate(base, models, data, args, seed, gain, truth, cutoffs):
    prefix, done5, start, at5, goal, normalized, _ = prepare_starts(base, models, data, args, seed, gain, "planned", 0)
    initial_evidence = evidence(models, start, at5, normalized)
    route5 = choose(initial_evidence, cutoffs[0])
    second = plan(models, at5, goal, route5, args, seed, 5, 5)[:, 0]
    history = np.concatenate((prefix, second.cpu().numpy()), axis=1)
    envs = [sv.make_env(args.task) for _ in prefix]
    try:
        done10 = replay(envs, data, args, history, gain)
        if any(first and not second for first, second in zip(done5, done10)):
            raise RuntimeError("A completed five-step prefix failed to replay")
        at10 = sv.encode(base, [sv.shown_frame(env) for env in envs], args.device)
        normalized = ((second - models[0].mean) / models[0].scale).flatten(1)
        delta = evidence(models, at5, at10, normalized)
        route10 = choose(initial_evidence + delta, cutoffs[1])
        outcomes = {}
        for name, route in (("single", route5), ("reconsider", route10), ("known_at_10", np.full(len(route10), truth))):
            done = replay(envs, data, args, history, gain)
            if done != done10:
                raise RuntimeError("Shared ten-step prefix replay differed")
            for t in (10, 30):
                current = sv.encode(base, [sv.shown_frame(env) for env in envs], args.device)
                moves = plan(models, current, goal, route, args, seed, t, 4).flatten(1, 2).cpu().numpy()
                for i, (env, action) in enumerate(zip(envs, moves)):
                    if not done[i]:
                        done[i] = bridge.step(env, action, gain)
            outcomes[name] = [int(x) for x in done]
        return {"methods": outcomes, "route5": route5.tolist(), "route10": route10.tolist(), "true_mode": truth,
                "already_done": done10}
    finally:
        for env in envs:
            env.close()


def trial(base, scene, records, args, seed):
    drift = pc.DRIFT if args.task == "pusht" else REACHER_DRIFT
    stats = tuple(torch.as_tensor(scene[k], device=args.device) for k in ("norm_mean", "norm_std"))
    models = [ActionAdapter(base, torch.eye(2, device=args.device), stats)]
    for i, gain in enumerate(drift):
        stock = pc.record(base, stats, records, f"train_{i}", gain, args.device, args.task)
        models.append(fit(base, stock, stats, seed * 733 + i, args.steps))
    old = pc.record(base, stats, records, "old_test", pc.NOMINAL, args.device, args.task)
    cutoff_values = thresholds(models, old)
    gain = np.asarray(drift[-1], dtype=np.float32)
    shifted, indices = pc.shifted_goals(scene, gain, args.task)
    return {"old": evaluate(base, models, scene, args, seed, None, 0, cutoff_values),
            "new": evaluate(base, models, shifted, args, seed + 137, gain, len(models) - 1, cutoff_values),
            "new_scene_indices": indices, "thresholds": cutoff_values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sv.ENV_IDS, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--steps", type=int, default=90)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = sv.load_model(args.bundle, args.task, args.device)
    root = Path("runs") / args.name
    root.mkdir(parents=True, exist_ok=False)
    hashes = {}
    names = ("visual_two_probe.py", "unseen_actuator.py", "visual_actuator_context.py", "visual_recovery_pipeline.py",
             "pusht_continual.py", "pusht_data_bridge.py", "pusht_witness.py", "standard_visual.py",
             "protection.py", "propagation.py", "run.py")
    for name in names:
        raw = Path(__file__).with_name(name).read_bytes()
        (root / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    (root / "plan.md").write_bytes(Path("configs/visual_two_probe.md").read_bytes())
    for seed in args.seeds:
        evaluation, training = (args.bundle / args.task / f"novel_{k}" / f"{seed}.npz" for k in ("eval", "train"))
        out = root / str(seed)
        out.mkdir()
        write_json(out / "config.json", {**{k: v for k, v in vars(args).items() if k != "bundle"}, "seed": seed,
                                        "train_sha256": hashlib.sha256(training.read_bytes()).hexdigest(),
                                        "eval_sha256": hashlib.sha256(evaluation.read_bytes()).hexdigest()})
        meta = {"sources": hashes, "status": "running", "command": sys.argv, "torch": torch.__version__,
                "started": datetime.now(timezone.utc).isoformat(),
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU"}
        write_json(out / "metadata.json", meta)
        start = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            result = trial(model, bridge.load_windows(evaluation), pc.load(training), args, seed)
            elapsed = time.perf_counter() - start
            write_json(out / "metrics.json", {**result, "seconds": elapsed,
                                             "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
            meta["status"] = "ok"
            print(seed, {d: {m: sum(a) for m, a in result[d]["methods"].items()} for d in ("old", "new")},
                  round(elapsed, 1), flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(out / "metadata.json", meta)


if __name__ == "__main__":
    main()
