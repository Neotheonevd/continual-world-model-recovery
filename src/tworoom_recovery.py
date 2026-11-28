"""Require physical witnesses before testing visual dynamics reuse on TwoRoom."""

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
from visual_actuator_context import ActionAdapter, calibrate, control, fit


ROTATION = np.array([[0., 1.], [-1., 0.]], dtype=np.float32)
SEEDS = (2203, 2207, 2213, 2221)
CONFIRM_SEEDS = (2917,2927,2939,2953,2957,2963,2969,2971)
ALL_SEEDS = (*SEEDS,*CONFIRM_SEEDS)


def path_to_goal(env, gain):
    """Drive toward a traversable waypoint, and then to the physical target."""
    start = env.agent_position.numpy().copy()
    goal = env.target_position.numpy().copy()
    normal = 0 if env.wall_axis == 1 else 1
    doors = env.door_positions.numpy()
    door = doors[np.argmin(np.abs(doors - (start[1-normal] + goal[1-normal])/2))]
    center = np.empty(2, dtype=np.float32)
    center[normal], center[1-normal] = env.wall_pos, door
    direction = np.sign(goal[normal] - start[normal])
    pad = np.zeros(2, dtype=np.float32)
    pad[normal] = direction * 20
    points = [center-pad, center+pad, goal]
    commands = []
    for target in points:
        for _ in range(40):
            delta = target - env.agent_position.numpy()
            if np.linalg.norm(delta) < 3:
                break
            desired = delta / max(float(np.linalg.norm(delta)), 5.)
            command = gain.T @ desired
            commands.append(command)
            if bridge.step(env, [command], gain):
                return commands
            if len(commands) == 40:
                return None
    return None


def held_cases(seed, count, distance, near_door=False, *, generation_start=None, gains=(None, ROTATION), budget=40,
               return_commands=False, physics_by_gain=None):
    env = sv.make_env("tworoom")
    rng = np.random.default_rng(seed if generation_start is None else np.random.SeedSequence([seed,generation_start]))
    rows = {k: [] for k in ("episode", "start", "goal", "frames")}
    witnesses = []
    witness_commands = []
    physics_by_gain = (None,) * len(gains) if physics_by_gain is None else physics_by_gain
    try:
        slot = ALL_SEEDS.index(seed)
        first = 400 + 5000 * slot if generation_start is None else generation_start
        for stamp in rng.choice(np.arange(first, first + 5000), size=300, replace=False):
            env.reset(seed=int(stamp))
            start = env.agent_position.numpy().copy()
            goal = env.target_position.numpy().copy()
            normal = 0 if env.wall_axis == 1 else 1
            if near_door:
                side = rng.choice((-1., 1.))
                door = float(env.door_positions[0])
                start[normal] = env.wall_pos - side * rng.uniform(21., 33.)
                goal[normal] = env.wall_pos + side * rng.uniform(21., 33.)
                start[1-normal], goal[1-normal] = door + rng.uniform(-13., 13., 2)
                env.reset(seed=int(stamp), options={"state": start, "target_state": goal})
            span = np.linalg.norm(start-goal)
            if (start[normal]-env.wall_pos)*(goal[normal]-env.wall_pos) >= 0 or not distance[0] <= span <= distance[1]:
                continue
            options = {"state": start, "target_state": goal}
            goal_image = env._target_img.permute(1, 2, 0).numpy().copy()
            commands = []
            for gain, physics in zip(gains, physics_by_gain, strict=True):
                env.reset(seed=int(stamp), options=options)
                if physics is not None:
                    physics(env)
                transform = np.eye(2) if gain is None else gain
                commands.append(path_to_goal(env, transform))
            if any(not path or len(path) > budget for path in commands):
                continue
            witnesses.append([len(path) for path in commands])
            if return_commands:
                witness_commands.append(commands)
            for key, value in zip(rows, (stamp, start, goal, goal_image)):
                rows[key].append(value)
            if len(witnesses) == count:
                data = {k: np.asarray(v) for k, v in rows.items()}
                if return_commands:
                    data["witness_commands"] = witness_commands
                return data, witnesses
    finally:
        env.close()
    raise RuntimeError("Insufficient physically witnessed cross-room episodes")


def training_set(seed):
    rng = np.random.default_rng(seed)
    env = sv.make_env("tworoom")
    try:
        groups = {}
        start_seed = (60000 if seed in SEEDS else 1000000) + 5000 * ALL_SEEDS.index(seed)
        examples = rng.choice(np.arange(start_seed, start_seed + 5000), size=128, replace=False)
        for name, episode in zip(("train", "old_test"), np.split(examples, 2)):
            states, goals = [], []
            for stamp in episode:
                env.reset(seed=int(stamp))
                states.append(env.agent_position.numpy().copy())
                goals.append(env.target_position.numpy().copy())
            commands = np.repeat(rng.uniform(-.9, .9, (64, 10, 2)), 2, axis=1).astype(np.float32)
            groups.update({f"{name}_episode": episode, f"{name}_start": np.stack(states),
                           f"{name}_goal": np.stack(goals), f"{name}_commands": commands})
    finally:
        env.close()
    return groups


def random_outcomes(scene, gain, seed):
    rng = np.random.default_rng(seed)
    env = sv.make_env("tworoom")
    try:
        outcomes = []
        for i in range(len(scene["episode"])):
            bridge.initialize(env, scene, i, "tworoom")
            outcomes.append(int(bridge.step(env, rng.uniform(-1, 1, (50, 2)), gain)))
        return outcomes
    finally:
        env.close()


def trial(base, args, seed):
    records = training_set(seed)
    scene, witnesses = held_cases(seed, args.trials, args.distance, args.near_door)
    moves = torch.as_tensor(records["train_commands"], device=args.device)
    stats = moves.mean((0, 1)), moves.std((0, 1))
    fixed = ActionAdapter(base, torch.eye(2, device=args.device), stats)
    old = pc.record(base, stats, records, "old_test", None, args.device, "tworoom")
    fresh = pc.record(base, stats, records, "train", ROTATION, args.device, "tworoom")
    fitted = fit(base, fresh, stats, seed + 3189, args.steps)
    models = [fixed, fitted]
    cutoff = calibrate(models, old)
    baselines, training_seconds = {}, {}
    if args.replay_baselines:
        memory = pc.record(base, stats, records, "train", None, args.device, "tworoom")
        for method in ("ft", "er", "mir"):
            trial_model = copy.deepcopy(base)
            started = time.perf_counter()
            pc.train(trial_model, fresh, memory, method, args, seed + 3189)
            training_seconds[method] = time.perf_counter() - started
            baselines[method] = ActionAdapter(trial_model, torch.eye(2, device=args.device), stats)
    original = control(base, models, scene, args, seed + 19, None, 0, cutoff, extra_models=baselines)
    changed = control(base, models, scene, args, seed + 19, ROTATION, 1, cutoff, extra_models=baselines)
    for data, gain in ((original, None), (changed, ROTATION)):
        data["methods"]["random"] = random_outcomes(scene, gain, seed + 41)
    return {"old": original, "new": changed, "witness_lengths": witnesses, "matrix": fitted.matrix.cpu().tolist(),
            "threshold": cutoff, "episodes": scene["episode"].tolist(), "baseline_training_seconds": training_seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="S11-tworoom-recovery")
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--distance", nargs=2, type=float, default=(65, 300))
    parser.add_argument("--near-door", action="store_true")
    parser.add_argument("--replay-baselines", action="store_true")
    parser.add_argument("--updates", type=int, default=140)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=.00035)
    args = parser.parse_args()
    args.task = "tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = sv.load_model(args.bundle, args.task, args.device)
    root = Path("runs") / args.name
    root.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in ("tworoom_recovery.py", "visual_actuator_context.py", "visual_recovery_pipeline.py", "pusht_continual.py",
                 "pusht_data_bridge.py", "standard_visual.py", "pusht_witness.py", "protection.py", "propagation.py", "run.py"):
        content = Path(__file__).with_name(name).read_bytes()
        (root / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    plan = "tworoom_recovery" if args.name == "S11-tworoom-recovery" else "tworoom_near_gate"
    (root / "plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        out = root / str(seed)
        out.mkdir()
        write_json(out / "config.json", {**{k: v for k, v in vars(args).items() if k != "bundle"}, "seed": seed})
        meta = {"sources": hashes, "status": "running", "command": sys.argv, "torch": torch.__version__,
                "started": datetime.now(timezone.utc).isoformat(),
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU"}
        write_json(out / "metadata.json", meta)
        start = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            result = trial(model, args, seed)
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
