"""Check frozen PushT planning on disjoint windows of the authors' dataset."""

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from run import write_json
import standard_visual as sv


TASK = "pusht"
SEEDS = (1601, 1607, 1609, 1613)


def load_windows(path):
    with np.load(path, allow_pickle=False) as record:
        data = dict(record)
    data["frames"] = [np.asarray(Image.open(BytesIO(row[:size].tobytes())).convert("RGB"))
                      for row, size in zip(data["images"], data["sizes"])]
    return data


def initialize(env, data, pos, task=TASK, *, training=False, physics=None):
    seed = int(data["episode"][pos])
    if task == "reacher":
        env.reset(seed=seed)
        qpos, qvel = np.split(data["start"][pos], 2)
        env.set_state(qpos=qpos, qvel=qvel)
        if training:
            env.env.task.target_qpos = None
        else:
            env.set_target_qpos(data["goal"][pos])
    elif task == "tworoom":
        env.reset(seed=seed, options={"state": data["start"][pos], "target_state": data["goal"][pos]})
    else:
        env.reset(seed=seed, options={"state": data["start"][pos], "goal_state": data["goal"][pos]})
    if physics is not None:
        physics(env)


def reached(env, task, state, goal):
    if task == "pusht":
        return env.eval_state(goal, state)[0]
    return np.all(np.abs(state - goal) < env.env.task.qpos_threshold)


def apply_gain(action, gain):
    if gain is None:
        return action
    changed = action * gain if gain.ndim == 1 else action @ gain.T
    return changed.clip(-1, 1)


def step(env, commands, gain=None):
    for action in commands:
        applied = apply_gain(action, gain)
        _, _, done, _, _ = env.step(applied)
        if done:
            return True
    return False


@torch.no_grad()
def cem(model, observed, goal, n, rounds, rng, mean=None, *, horizon=sv.HORIZON, draws=None, return_elites=False,
        rollout=sv.rollout):
    batch = len(observed)
    if mean is None:
        mean = observed.new_zeros((batch, horizon, sv.BLOCK, 2))
    deviation = torch.ones_like(mean)
    rows = torch.arange(batch, device=observed.device)[:, None]
    for iteration in range(rounds):
        noise = (torch.randn((batch, n, horizon, sv.BLOCK, 2), generator=rng, device=observed.device)
                 if draws is None else draws[iteration])
        candidates = mean[:, None] + noise * deviation[:, None]
        candidates[:, 0] = mean
        forecast = rollout(model, observed, candidates.flatten(-2))[:, :, -1]
        loss = (forecast - goal[:, None]).square().sum(-1)
        elites = candidates[rows, loss.topk(max(4, n // 10), largest=False).indices]
        mean, deviation = elites.mean(1), elites.std(1)
    if return_elites:
        return torch.cat((mean[:, None], elites), dim=1)
    return mean


def evaluate(model, data, args, seed, blocks, *, gain=None, continuation=None, task=TASK):
    """Reinitialize the same physical windows, and measure real completion."""
    stats = tuple(torch.as_tensor(data[k], device=args.device) for k in ("norm_mean", "norm_std"))
    count = len(data["episode"])
    output, first_plan = [], []
    for offset in range(0, count, args.parallel):
        indices = range(offset, min(count, offset + args.parallel))
        envs = [sv.make_env(task) for _ in indices]
        try:
            for env, index in zip(envs, indices):
                initialize(env, data, index, task)
            done = [False] * len(indices)
            cached = None
            goal = sv.encode(model, [data["frames"][i] for i in indices], args.device)
            stride = blocks * sv.BLOCK
            first = [False] * len(indices)
            for t in range(0, sv.BUDGET, stride):
                if all(done):
                    break
                initial = sv.encode(model, [sv.shown_frame(env) for env in envs], args.device)
                rng = torch.Generator(device=args.device).manual_seed(19742 * seed + 131 * offset + t)
                planner = continuation if continuation is not None and t else model
                planned = cem(planner, initial, goal, args.samples, args.rounds, rng, cached)
                cached = torch.cat((planned[:, blocks:], torch.zeros_like(planned[:, :blocks])), dim=1) if blocks < sv.HORIZON else None
                raw = sv.decode_actions(planned, *stats).flatten(1, 2).cpu().numpy()
                if t == 0:
                    # This witness uses the selected plan with no replanning.
                    for k, (env, index) in enumerate(zip(envs, indices)):
                        first[k] = step(env, raw[k], gain)
                        initialize(env, data, index, task)
                for k, env in enumerate(envs):
                    if not done[k]:
                        done[k] = step(env, raw[k, :stride], gain)
            output.extend(done)
            first_plan.extend(first)
        finally:
            for env in envs:
                env.close()
    return {"outcomes": [int(x) for x in output], "first_plan": [int(x) for x in first_plan]}


def controls(data, seed, task=TASK):
    env = sv.make_env(task)
    rng = np.random.default_rng(seed)
    random, expert, restoration_error = [], [], []
    try:
        for i, actions in enumerate(data["commands"]):
            initialize(env, data, i, task)
            position = sv.observation(env, task)
            width = 4 if task == "pusht" else 2
            restoration_error.append(float(np.linalg.norm(position[:width] - data["start"][i, :width])))
            expert.append(step(env, actions))
            initialize(env, data, i, task)
            random.append(step(env, rng.uniform(-1, 1, (sv.BUDGET, 2))))
    finally:
        env.close()
    return {"witness": [int(x) for x in expert], "random": [int(x) for x in random], "reset_pos_error": restoration_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--name", default="S02-pusht-data")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--parallel", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    output = Path("runs") / args.name
    output.mkdir(parents=True, exist_ok=False)
    sources = {}
    for name in ("pusht_data_bridge.py", "pusht_lance_windows.py", "standard_visual.py", "run.py"):
        content = Path(__file__).with_name(name).read_bytes()
        (output / name).write_bytes(content)
        sources[name] = hashlib.sha256(content).hexdigest()
    (output / "plan.md").write_bytes(Path("configs/pusht_data_bridge.md").read_bytes())
    model = sv.load_model(args.bundle, TASK, args.device)
    for seed in args.seeds:
        window = args.bundle / TASK / "lance_windows" / f"{seed}.npz"
        data = load_windows(window)
        run = output / str(seed)
        run.mkdir()
        write_json(run / "config.json", {"seed": seed, "windows": len(data["episode"]),
                                        "mpc_samples": args.samples, "mpc_rounds": args.rounds,
                                        "parallel": args.parallel, "shard_sha256": str(data["shard_sha256"]),
                                        "window_sha256": hashlib.sha256(window.read_bytes()).hexdigest(),
                                        "dataset_action_count": int(data["norm_count"]),
                                        "mean": data["norm_mean"].tolist(), "std": data["norm_std"].tolist()})
        meta = {"sources": sources, "status": "running", "started": datetime.now(timezone.utc).isoformat(),
                "torch": torch.__version__, "command": sys.argv,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU"}
        write_json(run / "metadata.json", meta)
        start = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            results = controls(data, seed)
            methods = {}
            for b in (sv.HORIZON, 1):
                t0 = time.perf_counter()
                result = evaluate(model, data, args, seed, b)
                methods[f"stride_{sv.BLOCK * b}"] = {**result, "seconds": time.perf_counter() - t0}
            elapsed = time.perf_counter() - start
            write_json(run / "metrics.json", {**results, "methods": methods, "seconds": elapsed,
                                              "episodes": data["episode"].tolist(), "steps": data["step"].tolist(),
                                              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
            meta["status"] = "ok"
            print(seed, sum(results["witness"]), sum(results["random"]),
                  {k: sum(m["outcomes"]) for k, m in methods.items()}, round(elapsed, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(run / "metadata.json", meta)


if __name__ == "__main__":
    main()
