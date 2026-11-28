"""Test calibrated forecasts when the next update can mix different dynamics."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.func import jvp

from propagation import CONFIG as BASE, StepModel, auroc, costs, rollout, step, traces
from run import write_json


CONFIG = {
    **BASE, "seeds": [269, 271, 277, 281, 283, 293, 307, 311], "horizon": 12, "width": 256,
    "old_regimes": [-0.15, 0.0, 0.2], "extremes": [-1.0, 1.0],
    "weights": [0.0, 0.25, 0.5, 0.75, 1.0], "real_forks_by_weight": 2,
}


def tangent_ranks(net, base, data, directions, weights):
    states, controls, cue, goals = data
    detached = {k: p.detach() for k, p in base.items()}
    initial = states[:, :, 0]

    def simulate(p, local=False):
        return costs(rollout(net, p, initial, controls, cue, local), goals)

    before = simulate(detached)
    original = before.argmin(-1)
    rank = lambda values: values.argmin(-1) != original
    full_slopes = []
    local_slopes = []
    for direction in directions:
        _, full = jvp(simulate, (detached,), (direction,))
        _, local = jvp(lambda p: simulate(p, True), (detached,), (direction,))
        full_slopes.append(full)
        local_slopes.append(local)
    mixes = [((1 - w) * full_slopes[0] + w * full_slopes[1]) for w in weights]
    local_mixes = [((1 - w) * local_slopes[0] + w * local_slopes[1]) for w in weights]
    shifted = [{k: p + (1 - w) * directions[0][k] + w * directions[1][k]
                for k, p in detached.items()} for w in weights]
    actual_virtual = [simulate(p) for p in shifted]

    def probability(scores):
        return torch.stack([rank(x) for x in scores]).float().mean(0)

    selection = before.gather(1, original[:, None])
    gap = before - selection
    allowed = torch.ones_like(gap, dtype=torch.bool).scatter_(1, original[:, None], False)
    margins = gap.clamp_min(1e-6)
    avg = torch.stack(mixes).mean(0)
    ratio = (-(avg - avg.gather(1, original[:, None])) / margins).masked_fill(~allowed, -torch.inf)
    return {
        "margin": 1.0 / margins.masked_fill(~allowed, torch.inf).amin(-1),
        "mean_direction": ratio.amax(-1),
        "mean_probability": rank(before + avg).float(),
        "mixture_linear": probability([before + m for m in mixes]),
        "mixture_local": probability([before + m for m in local_mixes]),
        "mixture_virtual": probability(actual_virtual),
    }, original


def mix_batch(parts, size, fork_steps, share, generator):
    n = size * fork_steps
    hi = int(round(n * share))
    order = torch.as_tensor(generator.permutation(n), device=parts[0][0].device)
    return tuple(torch.cat((a[:n-hi], b[:hi]))[order] for a, b in zip(*parts))


def trial(family, seed, cfg, device, path):
    result = []
    started = time.perf_counter()
    torch.manual_seed(seed * 709 + 39)
    h, b = cfg["horizon"], cfg["batch"]
    tsp = cfg["train_steps"]
    phases = cfg["old_regimes"]
    k = cfg["fork_steps"]
    net = StepModel(cfg["width"]).to(device)
    old = dict(net.named_parameters())
    rng = np.random.default_rng(seed * 139 + 7)
    for stage, regime in enumerate(phases):
        key = seed * 100003 + stage * 211
        raw = traces(family, h, b * tsp, 1, regime, key + 11, device)
        for i in range(tsp):
            old = step(net, old, raw, i * b, b, cfg["lr"])
        held = [traces(family, h, cfg["anchor_size"], cfg["branches"], cue, key + 31 + i, device)
                for i, cue in enumerate(phases[:stage + 1])]
        data = tuple(torch.cat(items) for items in zip(*held))
        probe = [traces(family, h, 2 * b, 1, cue, key + 51 + i, device)
                 for i, cue in enumerate(cfg["extremes"])]
        directions = []
        for obs in probe:
            endpoint = step(net, old, obs, 0, 2 * b, cfg["lr"])
            directions.append({name: k * (endpoint[name] - p).detach() for name, p in old.items()})
        with torch.no_grad():
            score, orig = tangent_ranks(net, old, data, directions, cfg["weights"])
            state, action, cue, goal = data
            truth = costs(state[:, :, -1], goal)
            correct = orig == truth.argmin(-1)
            denom = (truth.max(-1).values - truth.min(-1).values).clamp_min(1e-7)
            ref = truth.gather(-1, orig[:, None]).squeeze(-1)
        for wi, weight in enumerate(cfg["weights"]):
            for fork in range(cfg["real_forks_by_weight"]):
                parts = [traces(family, h, b * k, 1, dom, key + 69 + 7 * wi + 2 * fork + i, device)
                         for i, dom in enumerate(cfg["extremes"])]
                novel = mix_batch(parts, b, k, weight, rng)
                new = old
                for t in range(k):
                    new = step(net, new, novel, t * b, b, cfg["lr"])
                with torch.no_grad():
                    costs_new = costs(rollout(net, new, state[:, :, 0], action, cue), goal)
                    action_new = costs_new.argmin(-1)
                    harm = (truth.gather(1, action_new[:, None]).squeeze(-1) - ref) / denom
                    info = {"correct": correct, "flip": action_new != orig, "harm": harm, **score}
                    row = {tag: tensor.cpu().numpy() for tag, tensor in info.items()}
                    row["weight"] = np.full(len(orig), weight)
                    row["stage"] = np.full(len(orig), stage)
                    result.append(row)
    arrays = {name: np.concatenate([row[name] for row in result]) for name in result[0]}
    np.savez_compressed(path / "predictions.npz", **arrays)
    eligible, flip = arrays.pop("correct"), arrays.pop("flip")
    harm = arrays.pop("harm")[eligible] > cfg["harm_threshold"]
    arrays.pop("weight")
    arrays.pop("stage")
    return {"harmful": int(harm.sum()), "eligible": int(eligible.sum()),
            "auroc": {name: auroc(harm, value[eligible]) for name, value in arrays.items()},
            "brier": {name: float(((arrays[name] - flip) ** 2).mean())
                      for name in ("mean_probability", "mixture_linear", "mixture_local", "mixture_virtual")},
            "actual_flip_rate": float(flip.mean()), "wall_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("runs/C08-update-mixture")
    root.mkdir(parents=True, exist_ok=False)
    files = {k: Path(__file__).with_name(k).read_bytes()
             for k in ("mixture.py", "run.py", "propagation.py")}
    for name, content in files.items():
        (root / name).write_bytes(content)
    (root / "plan.md").write_bytes(Path("configs/mixture.md").read_bytes())
    for family, seed in itertools.product(CONFIG["families"], CONFIG["seeds"]):
        path = root / f"{family}-{seed}"
        path.mkdir()
        write_json(path / "config.json", {**CONFIG, "family": family, "seed": seed, "device": args.device})
        meta = {"command": sys.argv, "sources": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                "status": "running", "torch": torch.__version__, "python": sys.version,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                "started": datetime.now(timezone.utc).isoformat()}
        write_json(path / "metadata.json", meta)
        try:
            data = trial(family, seed, CONFIG, args.device, path)
            write_json(path / "metrics.json", data)
            meta["status"] = "ok"
            print(path.name, data, flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(path / "metadata.json", meta)


if __name__ == "__main__":
    main()
