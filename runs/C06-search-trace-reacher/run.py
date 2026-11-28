"""Paired continual dynamics experiments with fixed offline behavior data."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys
import time
import traceback
import zlib

import numpy as np
import torch
from torch import nn
from torch.func import functional_call


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def transition(family, state, action, cue):
    pos, vel = state[..., :2], state[..., 2:]
    if family == "point":
        rotation = torch.stack((-pos[..., 1], pos[..., 0]), dim=-1)
        wall = (pos - 0.18 * cue).abs().sub(0.65).clamp_min(0)
        force = action * (0.9 + 0.30 * cue) + 0.85 * cue * rotation
        force = force - 3.7 * wall * (pos - 0.18 * cue).sign()
        vel = (0.93 - 0.11 * cue) * vel + 0.24 * force
        pos = pos + 0.36 * vel
    elif family == "pendulum":
        coupling = (pos.flip(-1) - pos).sin()
        force = (1.1 - 0.25 * cue) * action - (1.3 + 0.9 * cue) * pos.sin()
        vel = (0.91 + 0.06 * cue) * vel + 0.24 * (force + 0.65 * coupling)
        pos = pos + 0.31 * vel
    else:
        raise ValueError(f"Unknown dynamics {family}")
    return torch.cat((pos, vel), dim=-1)


def make_groups(cfg, count, contexts, device, seed, goal_shift=0.0):
    # Each group is independent and has a common start and distinct executed controls.
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(shape, generator=generator).to(device)

    k, h, dim = cfg["branches"], cfg["horizon"], cfg["nuisance_dims"]
    state = (rand(count, 4) - 0.5) * 1.7
    actions = (rand(count, k, h, 2) - 0.5) * 2.0
    goal = (rand(count, 2) - 0.5) * 2.0 + goal_shift
    cue = torch.as_tensor(contexts, device=device, dtype=torch.float32).reshape(count, 1, 1)
    start = state[:, None, :].expand(-1, k, -1)
    final = start
    for step in range(h):
        final = transition(cfg["family"], final, actions[:, :, step], cue)
    nuisance = torch.sin((final[..., :1] + 0.5 * final[..., 1:2] + cue)
                         * torch.arange(1, dim + 1, device=device)) * 0.4
    nuisance = nuisance + (rand(count, k, dim) - 0.5) * cfg["noise"] * 2
    features = torch.cat((start, cue.expand(-1, k, -1), actions.flatten(2)), dim=-1)
    return features, torch.cat((final, nuisance), dim=-1), goal


def outcomes(output, goals):
    return (output[..., :2] - goals[:, None]).square().sum(-1)


def per_group_loss(pred, target, goal, objective):
    if objective == "physical":
        return (pred[..., :4] - target[..., :4]).square().mean((1, 2))
    if objective == "cost":
        return (outcomes(pred, goal) - outcomes(target, goal)).square().mean(1)
    return (pred - target).square().mean((1, 2))


def decision_cost(pred, target, goal, temperature, permutation=False):
    actual = outcomes(target, goal)
    if permutation:
        actual = actual.roll(1, dims=-1)
    regret = actual - actual.min(dim=-1, keepdim=True).values
    return ((-outcomes(pred, goal) / temperature).softmax(-1) * regret).sum(-1)


def replay_indices(model, train, current, candidates, method, cfg):
    x, y, g = train
    scoring_backwards = 0
    scoring_forwards = 0
    if method == "uniform":
        return candidates[:cfg["replay"]], 0, 0
    if method == "uniform_matched":
        # Same virtual SGD and predictions as decision-delta, with independent scores.
        method, use_score = "decision_delta", False
    else:
        use_score = True
    overrides = None
    if method.endswith("_delta") or method in ("mir", "physical_mir"):
        params = dict(model.named_parameters())
        loss = per_group_loss(model(x[current]), y[current], g[current],
                              cfg["objective"]).mean()
        grads = torch.autograd.grad(loss, tuple(params.values()))
        overrides = {name: param.detach() - cfg["lr"] * grad.detach()
                     for (name, param), grad in zip(params.items(), grads)}
        scoring_backwards += len(current)
        scoring_forwards += len(current)
    with torch.no_grad():
        x_c, y_c, g_c = x[candidates], y[candidates], g[candidates]
        before = model(x_c)
        scoring_forwards += len(candidates)

        def score(output):
            if method.startswith("decision") or method == "shuffled_delta":
                return decision_cost(output, y_c, g_c, cfg["temperature"],
                                     permutation=method == "shuffled_delta")
            objective = "physical" if method.startswith("physical") else "all"
            return per_group_loss(output, y_c, g_c, objective)

        if overrides is None:
            priorities = score(before)
        else:
            after = functional_call(model, overrides, (x_c,))
            scoring_forwards += len(candidates)
            priorities = score(after) - score(before)
        if not use_score:
            return candidates[:cfg["replay"]], scoring_forwards, scoring_backwards
        indices = priorities.topk(cfg["replay"], sorted=True).indices
        return candidates[indices], scoring_forwards, scoring_backwards


@torch.no_grad()
def evaluate(model, batch, random=False):
    x, target, goal = batch
    prediction = model(x)
    pred_cost = outcomes(prediction, goal)
    actual = outcomes(target, goal)
    low = actual.min(-1).values
    high = actual.max(-1).values
    selection = pred_cost.argmin(-1, keepdim=True)
    range_ = (high - low).clamp_min(1e-7)
    chosen = actual.gather(-1, selection).squeeze(-1)
    observed_regret = (chosen - low) / range_
    random_regret = (actual.mean(-1) - low) / range_
    return {
        "n": len(x),
        "regret": (random_regret if random else observed_regret).mean().item(),
        "raw_regret": (chosen - low).mean().item(),
        "random_regret": random_regret.mean().item(),
        "action_accuracy": (selection.squeeze(-1) == actual.argmin(-1)).float().mean().item(),
        "mse": (prediction - target).square().mean().item(),
        "physical_mse": (prediction[..., :4] - target[..., :4]).square().mean().item(),
    }


def single_run(cfg):
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    split_base = {"validation": 110_000, "confirmation": 710_000}[cfg["split"]]
    seed = cfg["seed"]
    family_tag = zlib.crc32(cfg["family"].encode()) % 5000
    identity = split_base + seed * 1009 + family_tag
    torch.manual_seed(identity)
    rng = np.random.default_rng(identity + 3)
    storage_rng = np.random.default_rng(identity + 5)
    recent_rng = np.random.default_rng(identity + 7)
    steps, size = cfg["steps"], cfg["batch"]
    phases = list(cfg["phases"])
    cues = np.linspace(-1.0, 1.0, max(phases) + 1, dtype=np.float32)
    per_phase = steps * size
    contexts = np.repeat(cues[phases], per_phase)
    train = make_groups(cfg, len(contexts), contexts, device, identity + 11)
    held = []
    shifted = []
    for i, cue in enumerate(cues):
        held.append(make_groups(cfg, cfg["evaluation"], [cue] * cfg["evaluation"], device,
                                identity + 23 + 13 * i))
        shifted.append(make_groups(cfg, cfg["evaluation"], [cue] * cfg["evaluation"], device,
                                   identity + 149 + 13 * i, goal_shift=0.75))
    width = cfg["width"]
    model = nn.Sequential(nn.Linear(train[0].shape[-1], width), nn.SiLU(),
                          nn.Linear(width, width), nn.SiLU(),
                          nn.Linear(width, train[1].shape[-1])).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
    store = []
    records = []
    sizes = {"train_groups": 0, "replay_groups": 0, "score_forward_groups": 0,
             "score_backward_groups": 0, "observed_groups": len(contexts)}
    method = cfg["method"]
    initial = evaluate(model, held[phases[0]])
    train_seconds = 0.0
    for phase, regime in enumerate(phases):
        if device.type == "cuda":
            torch.cuda.synchronize()
        phase_started = time.perf_counter()
        start = phase * per_phase
        for offset in range(start, start + per_phase, size):
            current = torch.arange(offset, offset + size, device=device)
            idx = current
            if len(store) >= cfg["replay"]:
                pool = rng.choice(len(store), size=min(len(store), cfg["candidates"]), replace=False)
                memory = np.asarray(store)
                if method == "recent":
                    recent_count = max(1, cfg["replay"] // 2)
                    top = np.argsort(memory)[-max(recent_count, len(store) // 4):]
                    rec = recent_rng.choice(top, size=recent_count, replace=False)
                    pool = pool[~np.isin(pool, rec)]
                    chosen = np.concatenate((rec, pool))[:cfg["replay"]]
                    replay = torch.as_tensor(memory[chosen], device=device)
                elif method == "no_replay":
                    replay = current[:cfg["replay"]]
                else:
                    pool = torch.as_tensor(memory[pool], device=device)
                    replay, forwards, backwards = replay_indices(model, train, current, pool,
                                                                  method, cfg)
                    sizes["score_forward_groups"] += forwards
                    sizes["score_backward_groups"] += backwards
                idx = torch.cat((idx, replay))
                if method != "no_replay":
                    sizes["replay_groups"] += len(replay)
            optimizer.zero_grad(set_to_none=True)
            x, y, g = (data[idx] for data in train)
            loss = per_group_loss(model(x), y, g, cfg["objective"]).mean()
            loss.backward()
            optimizer.step()
            sizes["train_groups"] += len(idx)
            for new_id in range(offset, offset + size):
                if len(store) < cfg["capacity"]:
                    store.append(new_id)
                else:
                    slot = storage_rng.integers(new_id + 1)
                    if slot < cfg["capacity"]:
                        store[slot] = new_id
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds += time.perf_counter() - phase_started
        latest = phase * per_phase
        seen = sorted(set(phases[:phase + 1]))
        groups = {"current": regime, "seen": seen}
        main = {str(i): evaluate(model, held[i]) for i in seen}
        alt = {str(i): evaluate(model, shifted[i]) for i in seen}
        groups.update(eval=main, shifted_goals=alt,
                      old_buffer_groups=sum(i < latest for i in store))
        records.append(groups)
    if device.type == "cuda":
        torch.cuda.synchronize()
    old = [(rec["eval"][str(i)], rec["shifted_goals"][str(i)]) for rec in records
           for i in rec["seen"] if i != rec["current"]]
    current = [rec["eval"][str(rec["current"])]["regret"] for rec in records]
    return {
        "phase": records,
        "primary_old_regret": float(np.mean([a["regret"] for a, _ in old])) if old else None,
        "old_mse": float(np.mean([a["mse"] for a, _ in old])) if old else None,
        "random_old_regret": float(np.mean([a["random_regret"] for a, _ in old])) if old else None,
        "shifted_old_regret": float(np.mean([b["regret"] for _, b in old])) if old else None,
        "current_regret": float(np.mean(current)),
        "initial": initial,
        "budget": sizes,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": train_seconds,
        "wall_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    profile = json.loads(args.config.read_text())
    matrix = profile["matrix"]
    source = Path(__file__).read_bytes()
    source_sha = hashlib.sha256(source).hexdigest()
    root = args.runs / profile["id"]
    root.mkdir(parents=True, exist_ok=True)
    if (root / "source.py").exists() and (root / "source.py").read_bytes() != source:
        raise RuntimeError("Refusing to resume this matrix with different source")
    (root / "source.py").write_bytes(source)
    plan = args.config.with_suffix(".md").read_bytes()
    if (root / "plan.md").exists() and (root / "plan.md").read_bytes() != plan:
        raise RuntimeError("Refusing to resume this matrix with a different plan")
    (root / "plan.md").write_bytes(plan)
    for counter, values in enumerate(itertools.product(*matrix.values())):
        cfg = {**profile["defaults"], **dict(zip(matrix.keys(), values)), "device": args.device}
        name = f'{counter:03d}-{cfg["method"]}-{cfg["family"]}-{cfg["seed"]}'
        path = root / name
        path.mkdir(exist_ok=True)
        if (path / "config.json").exists():
            if json.loads((path / "config.json").read_text()) != cfg:
                raise RuntimeError(f"Configuration changed for {name}")
            if (path / "metadata.json").exists():
                print(f"{name} already recorded", flush=True)
                continue
        write_json(path / "config.json", cfg)
        metadata = {"id": name, "source_sha256": source_sha, "command": sys.argv,
                    "torch": torch.__version__, "numpy": np.__version__, "python": sys.version,
                    "hardware": torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
                    "platform": platform.platform(), "cuda": torch.version.cuda,
                    "started": datetime.now(timezone.utc).isoformat(), "status": "running"}
        write_json(path / "metadata.json", metadata)
        try:
            result = single_run(cfg)
            write_json(path / "metrics.json", result)
            metadata["status"] = "ok"
            print(f'{name} regret={result["primary_old_regret"]:.5f} '
                  f'wall={result["wall_seconds"]:.2f}s', flush=True)
        except Exception as error:
            metadata.update(status="error", error=type(error).__name__)
            (path / "error.log").write_text(traceback.format_exc())
            print(f"{name} {error!r}", flush=True)
            raise
        finally:
            metadata["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(path / "metadata.json", metadata)


if __name__ == "__main__":
    main()
