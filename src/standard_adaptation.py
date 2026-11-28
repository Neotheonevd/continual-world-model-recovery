"""Measure continual adaptation and forgetting with an official visual model."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import mse_loss

from run import write_json
import standard_visual as sv


SEEDS = (1511, 1523, 1531, 1543)
OLD = (1.0, 1.0)
SHIFT = ((0.55, 0.9), (1.25, 0.45), (0.45, 1.35))
LENGTH = 4
METHODS = ("ft", "er", "same_domain")


def record_embeddings(task, model, stats, gain, seed, count, device):
    """Collect independent visual trajectories. The learner sees commanded actions."""
    stream = sv.make_env(task)
    rng = np.random.default_rng(seed)
    accumulated, commands, pending_frames = [], [], []
    gain = np.asarray(gain, dtype=np.float32)
    try:
        for i in range(count):
            stream.reset(seed=seed + 101 * i)
            if task == "reacher":
                stream.env.task.target_qpos = None
            pending_frames.append(sv.shown_frame(stream))
            move = []
            for _ in range(LENGTH):
                for _ in range(sv.BLOCK):
                    action = sv.sample_action(task, stream, rng)
                    move.append(action)
                    stream.step((action * gain).clip(-1, 1))
                pending_frames.append(sv.shown_frame(stream))
            commands.append(move)
            if len(pending_frames) >= 40:
                accumulated.append(sv.encode(model, pending_frames, device).cpu())
                pending_frames.clear()
        if pending_frames:
            accumulated.append(sv.encode(model, pending_frames, device).cpu())
    finally:
        stream.close()
    observations = torch.cat(accumulated).reshape(count, LENGTH + 1, -1).to(device)
    actions = torch.as_tensor(np.asarray(commands), device=device, dtype=torch.float32)
    controls = ((actions - stats[0]) / stats[1]).reshape(count, LENGTH, -1)
    return observations, controls


def regression(model, observations, controls):
    states = observations[:, :-1]
    targets = observations[:, 1:]
    embedding = model.action_encoder(controls)
    first = model.predict(states[:, :3], embedding[:, :3])
    last = model.predict(states[:, 1:], embedding[:, 1:])[:, -1:]
    return mse_loss(torch.cat((first, last), 1), targets)


def score(model, data):
    with torch.no_grad():
        return regression(model, *data).item()


def train(model, stream, cache, updates, seed, lr, batch):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = [model.action_encoder, model.pred_proj]
    variables = []
    for part in groups:
        part.requires_grad_(True)
        variables.extend(part.parameters())
    optimizer = torch.optim.AdamW(variables, lr=lr)
    fresh_count = len(stream[0])
    recall_count = len(cache[0]) if cache is not None else 0
    device = stream[0].device
    for _ in range(updates):
        pos = torch.randint(fresh_count, (batch,), generator=generator).to(device)
        now = tuple(x[pos] for x in stream)
        loss = regression(model, *now)
        if cache is not None:
            recall = torch.randint(recall_count, (batch,), generator=generator).to(device)
            loss = loss + 0.5 * regression(model, *(x[recall] for x in cache))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite adaptation regression")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(variables, 1.0)
        optimizer.step()
    model.requires_grad_(False)


def trial(task, base, normalization, seed, args):
    device = args.device
    evaluation_seed = seed * 727 + 329
    scenes = sv.make_scenarios(task, seed + 200000, args.trials)
    fits = {m: copy.deepcopy(base) for m in METHODS}
    byte_size = (LENGTH + 1) * 192 * 4 + LENGTH * sv.BLOCK * 2 * 4
    retained = min(128, args.trajectories)
    old_data = record_embeddings(task, base, normalization, OLD, 4099 * seed + 11, retained, device)
    old_test = record_embeddings(task, base, normalization, OLD, 7129 * seed + 19, 80, device)
    history = {m: [] for m in ("frozen", *METHODS)}
    for phase, gain in enumerate(SHIFT):
        root = 59009 * seed + 2003 * phase
        data = record_embeddings(task, base, normalization, gain, root + 17, args.trajectories, device)
        alternate = record_embeddings(task, base, normalization, OLD, root + 31, args.trajectories, device)
        held = record_embeddings(task, base, normalization, gain, root + 91, 80, device)
        history["frozen"].append({"new_mse": score(base, held), "old_mse": score(base, old_test)})
        for mode, model in fits.items():
            fresh = alternate if mode == "same_domain" else data
            remembered = old_data if mode == "er" else None
            start = time.perf_counter()
            train(model, fresh, remembered, args.updates, root + 511, args.lr, args.batch)
            history[mode].append({"new_mse": score(model, held), "old_mse": score(model, old_test),
                                  "training_seconds": time.perf_counter() - start})
    scores = {}
    for method, model in {"frozen": base, **fits}.items():
        start = time.perf_counter()
        record = sv.evaluate(task, model, scenes, device, normalization, args.samples, args.rounds, evaluation_seed)
        scores[method] = {**record, "stages": history[method], "eval_seconds": time.perf_counter() - start}
    return {"methods": scores, "goals": [s.seed for s in scenes], "er_bytes": byte_size * retained}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sv.ENV_IDS)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--trajectories", type=int, default=128)
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=.00035)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    output = Path("runs") / args.name
    output.mkdir(parents=True, exist_ok=False)
    names = ("standard_adaptation.py", "standard_visual.py", "run.py")
    source = {name: Path(__file__).with_name(name).read_bytes() for name in names}
    for name, content in source.items():
        (output / name).write_bytes(content)
    (output / "plan.md").write_bytes(Path("configs/standard_adaptation.md").read_bytes())
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in source.items()}
    checkpoint = hashlib.sha256((args.bundle / args.task / "weights.pt").read_bytes()).hexdigest()
    model = sv.load_model(args.bundle, args.task, args.device)
    stats = tuple(torch.as_tensor(x, device=args.device) for x in sv.calibration(args.task))
    for seed in args.seeds:
        part = output / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "task": args.task, "update_repeats": args.updates,
                                         "trajectory_count": args.trajectories, "batch": args.batch, "lr": args.lr,
                                         "mpc_samples": args.samples, "mpc_rounds": args.rounds, "trials": args.trials,
                                         "drifts": SHIFT, "weights_sha256": checkpoint})
        meta = {"sources": hashes, "status": "running", "started": datetime.now(timezone.utc).isoformat(),
                "torch": torch.__version__, "command": sys.argv,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU"}
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            report = trial(args.task, model, stats, seed, args)
            elapsed = time.perf_counter() - started
            write_json(part / "metrics.json", {**report, "seconds": elapsed,
                                              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
            meta["status"] = "ok"
            print(seed, {m: round(r["success"], 3) for m, r in report["methods"].items()}, round(elapsed, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
