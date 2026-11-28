"""Study task completion and mode recovery after a hidden mid-rollout switch."""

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
from visual_actuator_context import ActionAdapter, calibrate, evidence, fit, prepare_starts
from visual_recovery_pipeline import REACHER_DRIFT
from visual_two_probe import plan


METHODS = ("fixed", "cumulative", "decay", "cusum", "known")
SWITCH = 15


def select_windows(data, gain, order, task):
    scenes = {key: [] for key in ("episode", "start", "goal", "frames")}
    witnesses = []
    env = sv.make_env(task)
    try:
        for row, commands in enumerate(data["commands"]):
            bridge.initialize(env, data, row, task, training=True)
            for t, a in enumerate(commands):
                env.step(bridge.apply_gain(a, gain[order[t >= SWITCH]]))
            goal = sv.observation(env, task)
            image = sv.shown_frame(env)
            targets = {**data, "goal": data["goal"].copy()}
            targets["goal"][row] = goal
            bridge.initialize(env, targets, row, task)
            if bridge.reached(env, task, sv.observation(env, task), goal):
                continue
            first_goal = None
            for t, a in enumerate(commands):
                if bridge.step(env, [a], gain[order[t >= SWITCH]]):
                    first_goal = t + 1
                    break
            if first_goal is not None and first_goal > SWITCH:
                for key, value in zip(scenes, (data["episode"][row], data["start"][row], goal, image)):
                    scenes[key].append(value)
                witnesses.append(first_goal)
    finally:
        env.close()
    if not witnesses:
        raise RuntimeError(f"No witnessed outcome after dynamics changed for {task}, {order}")
    return {**data, **{key: np.asarray(rows) for key, rows in scenes.items()}}, witnesses


def paired_scores(models, states, commands):
    parts = [evidence(models, states[:, t], states[:, t + 1], commands[:, t]) for t in range(commands.shape[1])]
    predictions = torch.stack(parts, dim=1)
    return (predictions[:, :, 0] - predictions[:, :, 1]).cpu().numpy()


def sequential_parameters(models, old, new):
    original, changed = (paired_scores(models, *store) for store in (old, new))
    center = float((np.median(original) + np.median(changed)) / 2)
    # Each mode has its own null score distribution and alarm threshold.
    thresholds = []
    for mode, data in enumerate((original, changed)):
        weight = 1 - 2 * mode
        increments = weight * (data - center)
        maxima = np.zeros(len(increments))
        statistic = np.zeros(len(increments))
        for block in increments.T:
            statistic = np.maximum(0., statistic + block)
            maxima = np.maximum(maxima, statistic)
        thresholds.append(max(1e-7, float(np.quantile(maxima, .95))))
    return center, np.asarray(thresholds)


@torch.no_grad()
def branch(base, models, scene, args, seed, gains, order, initial, cutoff, alarm, method):
    prefix, completed, start, current, goal, normalized, _ = initial
    n = len(prefix)
    envs = [sv.make_env(args.task) for _ in range(n)]
    completion_steps = [5 if value else None for value in completed]
    first = evidence(models, start, current, normalized).cpu().numpy()
    increment = first[:, 0] - first[:, 1]
    mode = (increment > cutoff).astype(int)
    cumulative = increment.copy()
    decayed = increment.copy()
    running = np.zeros(n)
    center, threshold = alarm
    route_log, alive_log = [], []
    try:
        for row, env in enumerate(envs):
            bridge.initialize(env, scene, row, args.task)
            if bridge.step(env, prefix[row], gains[order[0]]) != completed[row]:
                raise RuntimeError("Shared first five actions did not replay exactly")
        for t in range(5, 50, sv.BLOCK):
            truth = order[t >= SWITCH]
            if method == "known":
                mode[:] = truth
            route_log.append(mode.tolist())
            alive_log.append([value is None for value in completion_steps])
            horizon = min(sv.HORIZON, (50 - t) // sv.BLOCK)
            controls = plan(models, current, goal, mode, args, seed, t, horizon)[:, 0]
            action_values = controls.cpu().numpy()
            for row, env in enumerate(envs):
                if completion_steps[row] is None:
                    for k, a in enumerate(action_values[row], start=1):
                        if bridge.step(env, [a], gains[truth]):
                            completion_steps[row] = t + k
                            break
            if t + sv.BLOCK >= 50:
                break
            observed = sv.encode(base, [sv.shown_frame(env) for env in envs], args.device)
            normalized = ((controls-models[0].mean)/models[0].scale).flatten(1)
            scores = evidence(models, current, observed, normalized).cpu().numpy()
            increment = scores[:, 0] - scores[:, 1]
            current = observed
            if method == "cumulative":
                cumulative += increment
                mode = (cumulative > cutoff * (t // sv.BLOCK + 1)).astype(int)
            elif method == "decay":
                decayed = .5 * decayed + .5 * increment
                mode = (decayed > cutoff).astype(int)
            elif method == "cusum":
                running = np.maximum(0., running+(1-2*mode)*(increment-center))
                alerts = running > threshold[mode]
                mode[alerts] = 1 - mode[alerts]
                running[alerts] = 0.
        return {"outcomes": [int(value is not None) for value in completion_steps], "completion_steps": completion_steps,
                "routes": route_log, "still_active": alive_log}
    finally:
        for env in envs:
            env.close()


def trial(base, scene, records, args, seed):
    drift = pc.DRIFT if args.task == "pusht" else REACHER_DRIFT
    gains = (None, np.asarray(drift[-1], dtype=np.float32))
    stats = tuple(torch.as_tensor(scene[k], device=args.device) for k in ("norm_mean", "norm_std"))
    original = ActionAdapter(base, torch.eye(2, device=args.device), stats)
    training = pc.record(base, stats, records, "train_2", gains[1], args.device, args.task)
    fitted = fit(base, training, stats, seed*733+2, args.steps)
    models = [original, fitted]
    old = pc.record(base, stats, records, "old_test", None, args.device, args.task)
    changed = pc.record(base, stats, records, "test_2", gains[1], args.device, args.task)
    cutoff, alarm = calibrate(models, old), sequential_parameters(models, old, changed)
    direction = {}
    for i, name in enumerate(("old_to_new", "new_to_old")):
        order = (i, 1-i)
        cases, witness = select_windows(scene, gains, order, args.task)
        seed_id = seed+30011*i
        initial = prepare_starts(base, models, cases, args, seed_id, gains[i], "planned", 0)
        outputs = {m: branch(base, models, cases, args, seed_id, gains, order, initial, cutoff, alarm, m) for m in METHODS}
        direction[name] = {"methods": outputs, "witness_steps": witness, "episode": cases["episode"].tolist()}
    return {**direction, "threshold": cutoff, "cusum_center": alarm[0], "cusum_threshold": alarm[1].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sv.ENV_IDS, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--samples", type=int, default=104)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--steps", type=int, default=90)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = sv.load_model(args.bundle, args.task, args.device)
    root = Path("runs") / args.name
    root.mkdir(parents=True, exist_ok=False)
    files = ("visual_switching.py", "visual_two_probe.py", "visual_actuator_context.py", "visual_recovery_pipeline.py",
             "pusht_continual.py", "pusht_data_bridge.py", "pusht_witness.py", "standard_visual.py",
             "unseen_actuator.py", "protection.py", "propagation.py", "run.py")
    hashes = {}
    for name in files:
        content = Path(__file__).with_name(name).read_bytes()
        (root / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    (root / "plan.md").write_bytes(Path("configs/visual_switching.md").read_bytes())
    for seed in args.seeds:
        evaluation, learning = (args.bundle / args.task / f"novel_{k}" / f"{seed}.npz" for k in ("eval", "train"))
        out = root / str(seed)
        out.mkdir()
        config = {k: v for k, v in vars(args).items() if k != "bundle"}
        write_json(out / "config.json", {**config, "seed": seed, "switch_step": SWITCH,
                                        "training_sha256": hashlib.sha256(learning.read_bytes()).hexdigest(),
                                        "eval_sha256": hashlib.sha256(evaluation.read_bytes()).hexdigest()})
        meta = {"sources": hashes, "status": "running", "command": sys.argv, "torch": torch.__version__,
                "started": datetime.now(timezone.utc).isoformat(),
                "hardware": torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(out / "metadata.json", meta)
        started = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            result = trial(model, bridge.load_windows(evaluation), pc.load(learning), args, seed)
            elapsed = time.perf_counter()-started
            write_json(out / "metrics.json", {**result, "seconds": elapsed,
                                             "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device=="cuda" else None})
            meta["status"] = "ok"
            for key in ("old_to_new", "new_to_old"):
                print(seed, key, len(result[key]["witness_steps"]), {m: sum(r["outcomes"]) for m,r in result[key]["methods"].items()},
                      round(elapsed, 1), flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(out / "metadata.json", meta)


if __name__ == "__main__":
    main()
