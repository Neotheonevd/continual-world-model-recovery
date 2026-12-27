"""Continually update the visual predictor, with replay and projection controls."""

import argparse
from datetime import datetime, timezone
import itertools
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.func import functional_call, jacrev

import balance
import visual_data as vd
import visual_pilot as vp
from continual import condition, merge, sample_set
from propagation import batch_data, step
from protection import flatten, project, unpack
from run import write_json


PHASES = (-0.72, -0.22, 0.47, 0.92, -0.72)
METHODS = {
    "baselines": ("ft", "er", "der", "agem"),
    "confirm": ("ft", "er", "der", "agem", "scale", "terminal", "viability"),
}
SEEDS = {"baselines": (719, 727), "confirm": (733, 739, 743, 751, 757, 761)}
SETTINGS = {**vp.CFG, "blocks": 6, "fork_steps": 5, "archive_draws": 96,
            "memory_budget": 60_000, "replay_n": 12, "guard_pool": 64,
            "guard_count": 12, "reserve": 0.5, "adaptation_tolerance": 0.05,
            "current_calibration": 64, "mpc_trials_per_regime": 48}


def prepare_shared(family, seed, eye, device, cfg, *, phases=PHASES):
    base_seed = 109931 * seed
    train, calibration, test = [], [], []
    for i, cue in enumerate(phases):
        key = base_seed + 257 * i
        steps = cfg["warm_steps"] if i < 2 else cfg["blocks"] * cfg["fork_steps"]
        sizes = (steps * cfg["batch"], cfg["blocks"] * cfg["current_calibration"], 224)
        for bank, size, gap in zip((train, calibration, test), sizes, (11, 73, 131)):
            batch = vd.collect(family, cfg["horizon"], size, 1, cue, key + gap, eye, device,
                               mode=cfg.get("obs_mode", "visual"), absorbing=cfg.get("absorbing", False))
            bank.append(batch)
    return train, calibration, test


def predict(net, params, sequence):
    x, a, c, _ = batch_data(sequence, 0, len(sequence[0]))
    return functional_call(net, params, (x, a, c))


class Replay:
    def __init__(self, budget, seed):
        self.budget = budget
        self.rng = np.random.default_rng(seed)
        self.keys = None
        self.items = None
        self.targets = None
        self.row_bytes = None

    def append(self, batch, pred=None):
        n = len(batch[0])
        keys = self.rng.random(n)
        self.row_bytes = sum(x[0].numel() * x.element_size() for x in batch)
        if pred is not None:
            pred = pred.half()
            self.row_bytes += pred[0].numel() * pred.element_size()
        if self.items is not None:
            batch = merge((self.items, batch))
            keys = np.concatenate((self.keys, keys))
            if pred is not None:
                pred = torch.cat((self.targets, pred))
        ids = np.argsort(keys)[:self.budget // self.row_bytes]
        self.keys = keys[ids]
        chosen = torch.as_tensor(ids, device=batch[0].device)
        self.items = sample_set(batch, chosen)
        self.targets = pred[chosen] if pred is not None else None

    def draw(self, size):
        ids = self.rng.choice(len(self.keys), min(size, len(self.keys)), replace=False)
        index = torch.as_tensor(ids, device=self.items[0].device)
        return sample_set(self.items, index), self.targets[index] if self.targets is not None else None

    def bytes(self):
        return 0 if self.keys is None else len(self.keys) * self.row_bytes


def learn(net, theta, fresh, archive, method, cfg):
    x, a, c, y = batch_data(fresh, 0, len(fresh[0]))
    now = functional_call(net, theta, (x, a, c))
    l_new = (now - y).square().mean()
    params = tuple(theta.values())
    if method in ("er", "der", "agem"):
        old, targets = archive.draw(cfg["replay_n"])
        historic = predict(net, theta, old)
        old_loss = (historic - old[0][:, :, 1:]).square().mean()
        if method == "agem":
            g = flatten(dict(zip(theta, torch.autograd.grad(l_new, params))))
            ref = flatten(dict(zip(theta, torch.autograd.grad(old_loss, params))))
            alignment = torch.dot(g, ref)
            projected = g - alignment.clamp_max(0) * ref / ref.square().sum().clamp_min(1e-12)
            return {key: val.detach().requires_grad_()
                    for key, val in unpack(flatten(theta) - cfg["lr"] * projected, theta).items()}
        loss = l_new + 0.5 * old_loss
        if method == "der":
            loss = loss + 0.5 * (historic - targets.float()).square().mean()
    elif method == "mir":
        incoming = torch.autograd.grad(l_new, params, retain_graph=True)
        shifted = {k: v.detach() - cfg["lr"] * g.detach()
                   for (k, v), g in zip(theta.items(), incoming)}
        pool, _ = archive.draw(cfg["guard_pool"])
        with torch.no_grad():
            target = pool[0][:, :, 1:]
            before, after = predict(net, theta, pool), predict(net, shifted, pool)
            difference = ((after - target).square() - (before - target).square()).mean((1, 2, 3))
            indices = difference.topk(min(len(difference), cfg["replay_n"])).indices
        old = sample_set(pool, indices)
        loss = l_new + 0.5 * (predict(net, theta, old) - old[0][:, :, 1:]).square().mean()
    else:
        loss = l_new
    grads = torch.autograd.grad(loss, params)
    return {k: (v - cfg["lr"] * g).detach().requires_grad_()
            for (k, v), g in zip(theta.items(), grads)}


def risk(family, out, terminal):
    return vp.risks(family, out[..., -1, :]) if terminal else vp.path_risk(family, out)


def old_controls(family, history, cfg, seed):
    states, commands, contexts, _ = history
    n = len(states)
    generator = torch.Generator().manual_seed(seed)
    count = 7
    horizon = cfg["mpc_horizon"]
    device = states.device
    proposal = 2 * torch.rand((n, count, horizon, 1), generator=generator).to(device) - 1
    if family == "cartpole":
        proposal = torch.where(proposal >= 0, 1.0, -1.0)
    controls = torch.cat((proposal, torch.zeros_like(proposal)), -1)
    controls = torch.cat((commands[:, :, :horizon], controls), dim=1)
    ctx = contexts[:, :1].expand(-1, count + 1, -1)
    initial = states[:, :1, 0].expand(-1, count + 1, -1)
    return initial, controls, ctx


def guard(net, theta, update, anchors, adapt, family, terminal, cfg, seed):
    base = flatten(theta).detach()
    x, commands, context = old_controls(family, anchors, cfg, seed)
    with torch.no_grad():
        before = balance.path(net, theta, x, commands, context)
        future = balance.path(net, unpack(base + update, theta), x, commands, context)
        # Both guards evaluate the same formerly preferred imagined action.
        preferred = vp.path_cost(family, before).argmin(dim=-1, keepdim=True)
        miss = risk(family, before, terminal).gather(-1, preferred).squeeze(-1)
        after = risk(family, future, terminal).gather(-1, preferred).squeeze(-1)
        margin = 1 - miss
        urgency = ((after - miss) / margin.clamp_min(1e-5)).masked_fill(margin <= 1e-5, -torch.inf)
        count = min(cfg["guard_count"], int(torch.isfinite(urgency).sum()))
        if not count:
            return update, 0.0, 0
        top = urgency.topk(count).indices
        a = commands[top, preferred[top, 0]][:, None]
        x = x[top, :1]
        context = context[top, :1]

    def slack(vector):
        forecast = balance.path(net, unpack(vector, theta), x, a, context)
        return (1 - risk(family, forecast, terminal))[:, 0]

    rows = jacrev(slack)(base)
    floor = -(1 - cfg["reserve"]) * margin[top]
    row, lower = adapt
    applied, residue = project(update, torch.cat((rows, row[None]), dim=0),
                               torch.cat((floor, lower[None])))
    return applied, residue, count


def update_once(net, theta, incoming, cal, archive, method, family, cfg, stage, index, seed):
    start = index * cfg["fork_steps"] * cfg["batch"]
    proposal = theta
    for j in range(cfg["fork_steps"]):
        lo = start + j * cfg["batch"]
        fresh = tuple(a[lo:lo + cfg["batch"]] for a in incoming)
        next_params = learn(net, proposal, fresh, archive, method, cfg)
        proposal = limit_step(proposal, next_params, cfg["max_step_norm"]) if "max_step_norm" in cfg else next_params
    if method not in ("viability", "terminal", "scale"):
        return proposal, 0.0, 0
    base = flatten(theta).detach()
    update = flatten(proposal).detach() - base
    adapt = condition(net, theta, base, update, cal, index, cfg)
    historic, _ = archive.draw(cfg["guard_pool"])
    applied, residual, count = guard(net, theta, update, historic, adapt, family,
                                     method == "terminal", cfg, seed + stage * 119 + index)
    if method == "scale":
        n = cfg["current_calibration"]
        rows = tuple(a[index*n:(index+1)*n] for a in cal)
        with torch.no_grad():
            reference = vp.regression_mse(net, unpack(base + applied, theta), rows)
            fraction = min(np.linspace(0, 1, 21), key=lambda s: abs(reference -
                vp.regression_mse(net, unpack(base + s * update, theta), rows)))
            applied = fraction * update
    return {key: val.detach().requires_grad_() for key, val in unpack(base + applied, theta).items()}, residual, count


def limit_step(before, after, maximum):
    origin = flatten(before).detach()
    shift = flatten(after).detach() - origin
    multiplier = maximum / shift.norm().clamp_min(maximum)
    return {key: value.detach().requires_grad_()
            for key, value in unpack(origin + multiplier * shift, before).items()}


def trial(family, seed, eye, device, cfg, strategy, methods, shared=None):
    started = time.perf_counter()
    torch.manual_seed(seed * 317 + 73)
    model = vp.VisualStep(cfg["width"]).to(device)
    initialization = dict(model.named_parameters())
    data = shared or prepare_shared(family, seed, eye, device, cfg)
    train, calibration, test = [[vd.materialize(raw, strategy, cue if strategy == "oracle" else None)
                                 for raw, cue in zip(bank, PHASES)] for bank in data]
    history_rng = np.random.default_rng(seed * 1619)
    historic = []
    for batch in train:
        positions = history_rng.choice(len(batch[0]), cfg["archive_draws"], replace=False)
        historic.append(sample_set(batch, torch.as_tensor(positions, device=device)))
    warm_record = []
    theta = initialization
    for i in (0, 1):
        for j in range(cfg["warm_steps"]):
            next_params = step(model, theta, train[i], j * cfg["batch"], cfg["batch"], cfg["lr"])
            theta = limit_step(theta, next_params, cfg["max_step_norm"]) if "max_step_norm" in cfg else next_params
        old = historic[i]
        with torch.no_grad():
            warm_record.append((old, predict(model, theta, old)))
    warm = vp.control(model, theta, eye, family, PHASES[:2], seed * 997 + 113, strategy,
                      device, cfg, mode=cfg.get("obs_mode", "visual"))
    result = {"nominal": warm}
    for method in methods:
        wall = time.perf_counter()
        archive = Replay(cfg["memory_budget"], seed * 109 + 49)
        for old, forecast in warm_record:
            archive.append(old, forecast if method == "der" else None)
        now = theta
        stages = []
        for i in range(2, len(PHASES)):
            residuals, counts = [], []
            for j in range(cfg["blocks"]):
                now, residue, count = update_once(model, now, train[i], calibration[i], archive,
                                                  method, family, cfg, i, j, seed * 929)
                residuals.append(residue)
                counts.append(count)
            with torch.no_grad():
                old = historic[i]
                teacher = predict(model, now, old) if method == "der" else None
                archive.append(old, teacher)
            new_mse = vp.regression_mse(model, now, test[i])
            old_mse = float(np.mean([vp.regression_mse(model, now, d) for d in test[:i]]))
            if not np.isfinite([new_mse, old_mse]).all():
                raise FloatingPointError(f"Non-finite held-out MSE for {method} after phase {i}")
            stages.append({"phase": i, "new_mse": new_mse, "old_mse": old_mse,
                           "memory_bytes": archive.bytes(), "memory_count": len(archive.keys),
                           "mean_guards": float(np.mean(counts)),
                           "max_qp_residual": max(residuals)})
        previous = tuple(p for p in dict.fromkeys(PHASES[:-1]) if p != PHASES[-1])
        mpc = vp.control(model, now, eye, family, previous, seed * 997 + 317, strategy, device, cfg,
                         mode=cfg.get("obs_mode", "visual"))
        result[method] = {"stages": stages, "failure": mpc["failure"], "closed_loop": mpc,
                          "mean_new_mse": float(np.mean([i["new_mse"] for i in stages])),
                          "mean_old_mse": float(np.mean([i["old_mse"] for i in stages])),
                          "seconds": time.perf_counter() - wall}
    return {"methods": result, "seconds": time.perf_counter() - started,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "peak_cuda_allocated": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "peak_cuda_reserved": torch.cuda.max_memory_reserved() if device == "cuda" else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--profile", choices=METHODS, required=True)
    ap.add_argument("--eye", required=True, type=Path)
    ap.add_argument("--id", required=True)
    ap.add_argument("--strategy", default="history", choices=("history", "snapshot", "no_actions", "oracle"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    cfg = SETTINGS
    root = Path("runs") / args.id
    root.mkdir(parents=True, exist_ok=False)
    plan = "visual_baselines.md" if args.profile == "baselines" else "visual_confirmation.md"
    if args.strategy == "oracle" and args.profile == "confirm":
        plan = "visual_oracle.md"
    files = ("visual_continual.py", "visual_pilot.py", "visual_data.py", "balance.py", "cartpole.py",
             "continual.py", "propagation.py", "protection.py", "run.py", "adaptation.py")
    hashes = vp.save_sources(root, files, "configs/" + plan)
    encoder = vd.Eye().to(args.device)
    encoder.load_state_dict(torch.load(args.eye, weights_only=True, map_location=args.device))
    encoder.requires_grad_(False).eval()
    for family, seed in itertools.product(vp.FAMILIES, SEEDS[args.profile]):
        directory = root / f"{family}-{seed}"
        directory.mkdir()
        config = {**cfg, "phases": PHASES, "family": family, "seed": seed,
                  "strategy": args.strategy, "cue_provided": args.strategy == "oracle",
                  "device": args.device, "methods": METHODS[args.profile], "eye": str(args.eye)}
        write_json(directory / "config.json", config)
        meta = vp.metadata(hashes, args.device)
        write_json(directory / "metadata.json", meta)
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            record = trial(family, seed, encoder, args.device, cfg, args.strategy, METHODS[args.profile])
            write_json(directory / "metrics.json", record)
            meta["status"] = "ok"
            print(directory.name, {k: [round(v["failure"], 4), round(v.get("mean_new_mse", 0.0), 6)]
                                   for k, v in record["methods"].items()}, "seconds",
                  round(record["seconds"], 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(directory / "metadata.json", meta)


if __name__ == "__main__":
    main()
