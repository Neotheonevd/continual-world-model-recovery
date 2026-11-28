"""Run measured, phase-wise witness protection on top of interference replay."""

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
import pusht_witness as pw
from run import write_json
import standard_visual as sv


REACHER_DRIFT = ((.65,.75), ((.20,.75),(-.65,.10)), ((.85,.20),(.25,-.75)))
SEEDS = (1847, 1861, 1867, 1871)
METHODS = {"ft": "ft", "mir": "mir", "random_witness": "mir", "witness": "mir"}


def run(base, evaluation, records, args, seed):
    task = args.task
    drift = pc.DRIFT if task == "pusht" else REACHER_DRIFT
    stats = tuple(torch.as_tensor(evaluation[k], device=args.device) for k in ("norm_mean", "norm_std"))
    fits = {m: copy.deepcopy(base) for m in METHODS}
    old = pc.record(base, stats, records, "old_test", pc.NOMINAL, args.device, task)
    memory = pc.record(base, stats, records, "memory", pc.NOMINAL, args.device, task)
    tracking = []
    for phase, gain in enumerate(drift):
        fresh = pc.record(base, stats, records, f"train_{phase}", gain, args.device, task)
        test = pc.record(base, stats, records, f"test_{phase}", gain, args.device, task)
        halfway = len(test[0]) // 2
        cal = tuple(x[:halfway] for x in test)
        held = tuple(x[halfway:] for x in test)
        train_seconds = {}
        step_seed = seed * 2213 + phase
        for name, method in METHODS.items():
            t0 = time.perf_counter()
            pc.train(fits[name], fresh, memory, method, args, step_seed)
            train_seconds[name] = time.perf_counter() - t0
        t0 = time.perf_counter()
        evidence, archive = pw.witnesses(base, fits["mir"], records, stats, args, step_seed, task)
        archive_seconds = time.perf_counter() - t0
        repairs = {}
        for name in ("random_witness", "witness"):
            t0 = time.perf_counter()
            fits[name], log = pw.correction(fits[name], base, evidence, cal, step_seed,
                                            random=name == "random_witness")
            repairs[name] = {**log, "seconds": time.perf_counter() - t0}
        tracking.append({"archive": archive, "archive_seconds": archive_seconds, "train_seconds": train_seconds,
                         "repairs": repairs, "witness_bytes": sum(x.numel() * x.element_size() for x in evidence),
                         "fit": {name: {"old_mse": pc.loss_on(model, old), "new_mse": pc.loss_on(model, held)}
                                 for name, model in {"frozen": base, **fits}.items()}})
    shift = np.asarray(drift[-1], dtype=np.float32)
    new, view = pc.shifted_goals(evaluation, shift, task)
    results = {}
    for name, model in {"frozen": base, **fits}.items():
        t0 = time.perf_counter()
        outcome = bridge.evaluate(model, evaluation, args, seed, args.stride, task=task)
        shifted = bridge.evaluate(model, new, args, seed + 1543, args.stride, task=task, gain=shift)
        results[name] = {"old": outcome, "new": shifted, **tracking[-1]["fit"][name], "eval_seconds": time.perf_counter() - t0}
    return {"methods": results, "phases": tracking, "new_goal_indices": view, "old_episodes": evaluation["episode"].tolist(),
            "memory_bytes": sum(x.numel() * x.element_size() for x in memory)}


def qualify(model, evaluation, args, seed):
    actual = bridge.controls(evaluation, seed, args.task)
    result = bridge.evaluate(model, evaluation, args, seed, args.stride, task=args.task)
    return {"controls": actual, "frozen": result, "episodes": evaluation["episode"].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sv.ENV_IDS, required=True)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--updates", type=int, default=90)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--stride", type=int, choices=(1, 5), default=5)
    parser.add_argument("--anchors", type=int, default=48)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--lr", type=float, default=.00035)
    parser.add_argument("--qualification", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = sv.load_model(args.bundle, args.task, args.device)
    root = Path("runs") / args.name
    root.mkdir(parents=True, exist_ok=False)
    fingerprints = {}
    for name in ("visual_recovery_pipeline.py", "pusht_continual.py", "pusht_witness.py", "pusht_data_bridge.py",
                 "standard_visual.py", "protection.py", "propagation.py", "run.py", "reacher_lance_windows.py"):
        content = Path(__file__).with_name(name).read_bytes()
        (root / name).write_bytes(content)
        fingerprints[name] = hashlib.sha256(content).hexdigest()
    (root / "plan.md").write_bytes(Path("configs/visual_recovery_pipeline.md").read_bytes())
    for seed in args.seeds:
        dataset = args.bundle / args.task
        eval_path = dataset / "pipeline_eval" / f"{seed}.npz"
        train_path = dataset / "pipeline_train" / f"{seed}.npz"
        evaluation = bridge.load_windows(eval_path)
        for key in ("episode", "start", "goal", "commands", "frames"):
            evaluation[key] = evaluation[key][:args.trials]
        part = root / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "task": args.task, "phase_updates": args.updates, "trials": args.trials,
                                         "lr": args.lr, "batch": args.batch, "samples": args.samples, "rounds": args.rounds,
                                         "stride": args.stride, "queries": args.anchors,
                                         "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
                                         "eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest()})
        meta = {"sources": fingerprints, "status": "running", "started": datetime.now(timezone.utc).isoformat(),
                "command": sys.argv, "torch": torch.__version__,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU"}
        write_json(part / "metadata.json", meta)
        t0 = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            report = qualify(model, evaluation, args, seed) if args.qualification else run(
                model, evaluation, pc.load(train_path), args, seed)
            elapsed = time.perf_counter() - t0
            write_json(part / "metrics.json", {**report, "seconds": elapsed,
                                              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
            meta["status"] = "ok"
            if args.qualification:
                print(seed, {key: sum(report["controls"][key]) for key in ("witness", "random")},
                      "frozen", sum(report["frozen"]["outcomes"]), round(elapsed, 1), flush=True)
            else:
                print(seed, {m: [sum(s[d]["outcomes"]) for d in ("old", "new")] for m,s in report["methods"].items()},
                      round(elapsed, 1), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
