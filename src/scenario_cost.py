"""Compare reused roll-forward tangents and batched virtual model rollouts."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.func import jvp, vmap

from mixture import CONFIG as BASE
from propagation import StepModel, costs, rollout, step, traces
from run import write_json


CFG = {**BASE, "anchor_size": 128, "train_steps": 192, "seeds": [401, 409, 419],
       "scenarios": [4, 16, 64, 128], "warmups": 2, "repeats": 5}


def measure(call, device):
    is_cuda = device == "cuda"
    for _ in range(CFG["warmups"]):
        call()
    if is_cuda:
        torch.cuda.synchronize()
    times, peaks = [], []
    result = None
    for _ in range(CFG["repeats"]):
        result = None
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()
            start_bytes = torch.cuda.memory_allocated()
        started = time.perf_counter()
        result = call()
        if is_cuda:
            torch.cuda.synchronize()
            peaks.append(torch.cuda.max_memory_allocated() - start_bytes)
        times.append((time.perf_counter() - started) * 1000.0)
    return result, {"ms": times, "median_ms": statistics.median(times),
                    "peak_incremental_bytes": max(peaks) if peaks else None}


def run(family, seed, device, interpolate=False):
    torch.manual_seed(seed * 119 + 37)
    rng = seed * 1009
    h, b = CFG["horizon"], CFG["batch"]
    net = StepModel(CFG["width"]).to(device)
    anchor = traces(family, h, CFG["anchor_size"], CFG["branches"], -0.3, rng + 23, device)
    initial, actions, cue, goal = anchor
    training = traces(family, h, CFG["train_steps"] * b, 1, -0.3, rng + 11, device)
    base = dict(net.named_parameters())
    for i in range(CFG["train_steps"]):
        base = step(net, base, training, i * b, b, CFG["lr"])
    directions = []
    for i, regime in enumerate(CFG["extremes"]):
        probe = traces(family, h, 2 * b, 1, regime, rng + 41 + i, device)
        proposed = step(net, base, probe, 0, 2 * b, CFG["lr"])
        directions.append({k: CFG["fork_steps"] * (proposed[k] - p).detach()
                           for k, p in base.items()})
    base = {k: p.detach() for k, p in base.items()}

    def terminal(params):
        return costs(rollout(net, params, initial[:, :, 0], actions, cue), goal)

    out = []
    with torch.no_grad():
        preferred = terminal(base).argmin(-1)
        for count in CFG["scenarios"]:
            weights = torch.linspace(0, 1, count, device=device)

            def linear():
                before, high = jvp(terminal, (base,), (directions[1],))
                _, low = jvp(terminal, (base,), (directions[0],))
                estimate = before + low + weights[:, None, None] * (high - low)
                return estimate.argmin(-1) != preferred

            def evaluate(nodes):
                layers = {}
                for name, value in base.items():
                    dims = (len(nodes),) + (1,) * value.ndim
                    alpha = nodes.reshape(dims)
                    lo, hi = (d[name] for d in directions)
                    layers[name] = value + lo + alpha * (hi - lo)
                return vmap(terminal)(layers)

            def full():
                return evaluate(weights).argmin(-1) != preferred

            def quadratic():
                x0, xmid, x1 = evaluate(weights.new_tensor((0.0, 0.5, 1.0)))
                w = weights[:, None, None]
                fitted = x0 + w * (-3 * x0 + 4 * xmid - x1) + w.square() * (2 * x0 - 4 * xmid + 2 * x1)
                return fitted.argmin(-1) != preferred

            if seed % 3:
                y, l = measure(linear, device)
                z, f = measure(full, device)
            else:
                z, f = measure(full, device)
                y, l = measure(linear, device)
            record = {"scenarios": count, "linear": l, "full_vmap": f,
                        "rank_flip_disagreement": (y != z).float().mean().item(),
                        "probability_mean_abs_error": (y.float().mean(0) - z.float().mean(0)).abs().mean().item()}
            if interpolate:
                q, qtime = measure(quadratic, device)
                record.update(quadratic=qtime, quadratic_flip_disagreement=(q != z).float().mean().item(),
                              quadratic_probability_l1=(q.float().mean(0) - z.float().mean(0)).abs().mean().item())
            out.append(record)
    return {"measurements": out}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--interpolate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.interpolate:
        CFG.update(seeds=[467, 479, 487], scenarios=[16, 128, 256])
    root = Path("runs/C11-interpolation" if args.interpolate else "runs/C09-scenario-cost")
    root.mkdir(parents=True, exist_ok=False)
    files = {name: Path(__file__).with_name(name).read_bytes()
             for name in ("scenario_cost.py", "mixture.py", "propagation.py", "run.py")}
    for name, content in files.items():
        (root / name).write_bytes(content)
    plan = "configs/interpolation.md" if args.interpolate else "configs/scenario_cost.md"
    (root / "plan.md").write_bytes(Path(plan).read_bytes())
    for family, seed in itertools.product(CFG["families"], CFG["seeds"]):
        path = root / f"{family}-{seed}"
        path.mkdir()
        write_json(path / "config.json", {**CFG, "seed": seed, "family": family, "device": args.device,
                                        "interpolate": args.interpolate})
        meta = {"status": "running", "command": sys.argv, "torch": torch.__version__,
                "sources": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                "started": datetime.now(timezone.utc).isoformat()}
        write_json(path / "metadata.json", meta)
        try:
            data = run(family, seed, args.device, args.interpolate)
            write_json(path / "metrics.json", data)
            meta["status"] = "ok"
            print(path.name, [(m["scenarios"], round(m["linear"]["median_ms"], 2),
                               round(m["full_vmap"]["median_ms"], 2),
                               round(m["rank_flip_disagreement"], 4),
                               round(m.get("quadratic", {}).get("median_ms", 0), 2),
                               round(m.get("quadratic_flip_disagreement", 0), 4))
                              for m in data["measurements"]], flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(path / "metadata.json", meta)


if __name__ == "__main__":
    main()
