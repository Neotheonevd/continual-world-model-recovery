"""Does rollout propagation predict which correct old decisions an update harms?"""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, jvp

from run import transition, write_json


CONFIG = {
    "families": ["point", "pendulum"],
    "horizons": [4, 12],
    "seeds": [31, 37, 41, 43, 47],
    "branches": 4,
    "train_steps": 144,
    "old_regimes": [-1.0, -0.6, -0.2],
    "future_regimes": [0.25, 0.6, 1.0],
    "batch": 24,
    "anchor_size": 256,
    "forks": 2,
    "fork_steps": 6,
    "lr": 0.09,
    "width": 128,
    "harm_threshold": 0.02,
}


def traces(family, horizon, count, branches, regime, seed, device):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(shape, generator=rng).to(device)

    initial = ((rand(count, 1, 4) - 0.5) * 1.7).expand(-1, branches, -1)
    cue = torch.full((count, branches, 1), regime, device=device)
    actions = (rand(count, branches, horizon, 2) - 0.5) * 2
    goals = (rand(count, 2) - 0.5) * 2
    states = [initial]
    for step in range(horizon):
        states.append(transition(family, states[-1], actions[:, :, step], cue))
    return torch.stack(states, dim=2), actions, cue, goals


class StepModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(7, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4))

    def forward(self, states, controls, cues):
        return states + self.model(torch.cat((states, controls, cues), dim=-1))


def batch_data(stream, start, count):
    states, actions, cue, _ = stream
    sl = slice(start, start + count)
    a = actions[sl]
    return states[sl, :, :-1], a, cue[sl, :, None].expand(*a.shape[:-1], cue.shape[-1]), states[sl, :, 1:]


def step(net, params, stream, start, count, lr):
    x, actions, cues, target = batch_data(stream, start, count)
    pred = functional_call(net, params, (x, actions, cues))
    loss = (pred - target).square().mean()
    grads = torch.autograd.grad(loss, tuple(params.values()))
    return {name: (p - lr * g).detach().requires_grad_()
            for (name, p), g in zip(params.items(), grads)}


def rollout(net, params, initial, actions, cue, local=False):
    state = initial
    for time_idx in range(actions.shape[-2]):
        if local:
            state = state.detach()
        state = functional_call(net, params, (state, actions[:, :, time_idx], cue))
    return state


def costs(x, goals):
    return (x[..., :2] - goals[:, None]).square().sum(-1)


def direction_scores(net, base, direction, anchors):
    states, actions, cue, goals = anchors
    initial = states[:, :, 0]
    target = states[:, :, -1]
    detached = {name: p.detach() for name, p in base.items()}
    pred, tangent = jvp(lambda p: rollout(net, p, initial, actions, cue), (detached,), (direction,))
    _, tangent_last = jvp(lambda p: rollout(net, p, initial, actions, cue, local=True),
                          (detached,), (direction,))
    old = costs(pred, goals)
    winner = old.argmin(dim=-1, keepdim=True)
    margins = old - old.gather(-1, winner)
    competitors = torch.ones_like(old, dtype=torch.bool).scatter_(-1, winner, False)

    def risk(delta):
        relative = delta - delta.gather(-1, winner)
        ratios = -relative / margins.clamp_min(1e-5)
        return ratios.masked_fill(~competitors, -torch.inf).max(-1).values

    virtual = rollout(net, {name: p + direction[name] for name, p in detached.items()},
                      initial, actions, cue)
    endpoint_diff = virtual - pred
    endpoint_grad = 2 * (pred[..., :2] - goals[:, None, :])
    initial_basis = torch.eye(4, device=pred.device, dtype=pred.dtype)
    jacobian = torch.stack([
        jvp(lambda x: rollout(net, detached, x, actions, cue),
            (initial,), (axis.expand_as(initial),))[1] for axis in initial_basis
    ], dim=-1)
    gain = torch.linalg.matrix_norm(jacobian, ord=2).max(-1).values
    physical_mir = ((virtual - target).square() - (pred - target).square()).mean((1, 2))
    error = (pred - target).square().mean((1, 2))
    return {
        "margin": 1 / margins.masked_fill(~competitors, torch.inf).min(-1).values.clamp_min(1e-5),
        "state_gain": gain,
        "mse": error,
        "mse_delta": physical_mir,
        "endpoint_change": endpoint_diff.square().mean((1, 2)),
        "local": risk((endpoint_grad * tangent_last[..., :2]).sum(-1)),
        "linear": risk((endpoint_grad * tangent[..., :2]).sum(-1)),
        "virtual": risk(costs(virtual, goals) - old),
    }, pred, winner.squeeze(-1)


def auroc(label, score):
    positives = score[label]
    negatives = np.sort(score[~label])
    if not len(positives) or not len(negatives):
        return None
    left = np.searchsorted(negatives, positives, side="left")
    right = np.searchsorted(negatives, positives, side="right")
    return float((left + right).mean() / (2 * len(negatives)))


def trial(family, horizon, seed, cfg, device, path):
    started = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed * 333 + 11)
    net = StepModel(cfg["width"]).to(device)
    trained = {name: p for name, p in net.named_parameters()}
    collected = []
    size, train_steps = cfg["batch"], cfg["train_steps"]
    for stage, regime in enumerate(cfg["old_regimes"]):
        train = traces(family, horizon, size * train_steps, 1, regime,
                       110_007 + seed * 1009 + stage, device)
        for k in range(train_steps):
            trained = step(net, trained, train, k * size, size, cfg["lr"])
        anchors = [traces(family, horizon, cfg["anchor_size"], cfg["branches"], old_regime,
                          172_019 + seed * 1009 + i, device)
                   for i, old_regime in enumerate(cfg["old_regimes"][:stage + 1])]
        anchors = tuple(torch.cat(parts) for parts in zip(*anchors))
        future = cfg["future_regimes"][stage]
        n_update = cfg["fork_steps"]
        probe = traces(family, horizon, size * 2, 1, future, 233_033 + seed * 1009 + stage, device)
        probe_params = step(net, trained, probe, 0, size * 2, cfg["lr"])
        direction = {key: (probe_params[key] - p).detach() * n_update for key, p in trained.items()}
        with torch.no_grad():
            scores, pred, chosen = direction_scores(net, trained, direction, anchors)
            states, actions, cue, goals = anchors
            actual = costs(states[:, :, -1], goals)
            scale = (actual.max(-1).values - actual.min(-1).values).clamp_min(1e-7)
            old_regret = actual.gather(-1, chosen[:, None]).squeeze(-1) - actual.min(-1).values
            correct = chosen == actual.argmin(-1)
        for fork in range(cfg["forks"]):
            novel = traces(family, horizon, size * n_update, 1, future,
                           300_059 + seed * 1009 + 10 * stage + fork, device)
            changed = trained
            for k in range(n_update):
                changed = step(net, changed, novel, k * size, size, cfg["lr"])
            with torch.no_grad():
                updated = rollout(net, changed, states[:, :, 0], actions, cue)
                new_choice = costs(updated, goals).argmin(-1)
                new_regret = actual.gather(-1, new_choice[:, None]).squeeze(-1) - actual.min(-1).values
                harm = (new_regret - old_regret) / scale
                # Each row retains the stage and fork for stratified analysis.
                entry = {"correct": correct, "harm": harm, **scores}
                row = {key: value.detach().cpu().numpy() for key, value in entry.items()}
                row["stage"] = np.full(len(correct), stage)
                row["fork"] = np.full(len(correct), fork)
                collected.append(row)
    data = {key: np.concatenate([r[key] for r in collected]) for key in collected[0]}
    np.savez_compressed(path / "predictions.npz", **data)
    correct = data.pop("correct")
    harm = data.pop("harm")
    data.pop("stage")
    data.pop("fork")
    labels = harm[correct] > cfg["harm_threshold"]
    return {"auroc": {key: auroc(labels, value[correct]) for key, value in data.items()},
            "eligible": int(correct.sum()), "queries": len(correct), "harmful": int(labels.sum()),
            "actual_harm_mean": float(harm[correct].mean()), "wall_seconds": time.perf_counter() - started,
            "parameters": sum(p.numel() for p in net.parameters()),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.runs / "C01-propagation"
    root.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).read_bytes()
    simulator = Path(__file__).with_name("run.py").read_bytes()
    (root / "source.py").write_bytes(source)
    (root / "simulator.py").write_bytes(simulator)
    (root / "plan.md").write_bytes(Path("configs/propagation.md").read_bytes())
    for family, horizon, seed in itertools.product(CONFIG["families"], CONFIG["horizons"], CONFIG["seeds"]):
        path = root / f"{family}-H{horizon}-{seed}"
        path.mkdir()
        write_json(path / "config.json", {**CONFIG, "family": family, "horizon": horizon,
                                         "seed": seed, "device": args.device})
        meta = {"command": sys.argv, "source_sha256": hashlib.sha256(source).hexdigest(),
                "simulator_sha256": hashlib.sha256(simulator).hexdigest(), "status": "running",
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
                "torch": torch.__version__, "numpy": np.__version__, "python": sys.version,
                "started": datetime.now(timezone.utc).isoformat()}
        write_json(path / "metadata.json", meta)
        try:
            metrics = trial(family, horizon, seed, CONFIG, args.device, path)
            write_json(path / "metrics.json", metrics)
            meta["status"] = "ok"
            print(path.name, metrics["harmful"], metrics["auroc"], flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(path / "metadata.json", meta)


if __name__ == "__main__":
    main()
