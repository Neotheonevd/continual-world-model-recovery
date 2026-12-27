"""Run a persistent parameter trajectory through repeated drift and revisits."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.func import functional_call

from adaptation import CONFIG as ADAPTATION_CONFIG, mpc
from propagation import StepModel, batch_data, step, traces
from protection import change_vector, decision_metrics, flatten, unpack
from run import write_json


SEEDS = [233, 239, 241, 251, 257, 263]
PHASES = [-0.9, -0.4, 0.1, 0.6, 1.0, 0.1, -0.9]
METHODS = ("full", "scale_90", "scale_75", "uniform_replay", "mse", "margin",
           "propagate", "propagate_blind")
CONFIG = {**ADAPTATION_CONFIG, "blocks": 8, "support_per_phase": 32,
          "current_calibration": 48, "heldout_per_regime": 256}


def merge(data):
    return tuple(torch.cat(items, dim=0) for items in zip(*data))


def sample_set(data, ids):
    return tuple(x[ids] for x in data)


def replay_as_one_branch(data):
    state, act, cue, goal = data
    return state[:, :1], act[:, :1], cue[:, :1], goal


def build_stream(family, seed, cfg, device, *, source=traces, phases=PHASES):
    h = cfg["horizon"]
    group_n = cfg["batch"]
    distinct = list(dict.fromkeys(phases))
    root_seed = 100003 * seed
    test = {cue: source(family, h, cfg["heldout_per_regime"], cfg["branches"], cue,
                        root_seed + 5001 + i, device) for i, cue in enumerate(distinct)}
    past_bank, stream = [], []
    for i, cue in enumerate(phases):
        base = root_seed + 101 * i
        count = group_n * (cfg["train_steps"] if i == 0 else cfg["blocks"] * cfg["fork_steps"])
        raw = source(family, h, count, 1, cue, base + 11, device)
        valid = source(family, h, cfg["blocks"] * cfg["current_calibration"], 1, cue, base + 21, device)
        old = merge(past_bank) if past_bank else None
        stream.append((raw, valid, old))
        past_bank.append(source(family, h, cfg["support_per_phase"], cfg["branches"],
                                cue, base + 33, device))
    return stream, test


def candidate_update(net, params, raw, support, block, cfg, replay, rng, device):
    b, k = cfg["batch"], cfg["fork_steps"]
    after = params
    for i in range(k):
        start = (block * k + i) * b
        if replay:
            past_ids = torch.as_tensor(rng.choice(len(support[0]), size=b // 2, replace=False),
                                       device=device)
            future = tuple(x[start:start + b] for x in raw)
            rows = merge((future, replay_as_one_branch(sample_set(support, past_ids))))
            after = step(net, after, rows, 0, b + b // 2, cfg["lr"])
        else:
            after = step(net, after, raw, start, b, cfg["lr"])
    return after


def condition(net, template, base, proposed, calibration, block, cfg):
    n = cfg["current_calibration"]
    x, a, c, target = batch_data(calibration, block * n, n)

    def loss(vector):
        out = functional_call(net, unpack(vector, template), (x, a, c))
        return (out - target).square().mean()

    trial = (base + proposed).requires_grad_()
    objective = loss(trial)
    grad = torch.autograd.grad(objective, trial)[0].detach()
    gain = (loss(base) - objective).detach().clamp_min(0)
    return -grad, -torch.dot(grad, proposed) - cfg["adaptation_tolerance"] * gain


def simulate_method(net, initial, stream, test, family, seed, method, cfg, device, *,
                    phases=PHASES, terminal=None, task_cost=None, special=None):
    start = time.perf_counter()
    rng = np.random.default_rng(seed * 177 + 83)
    params = initial
    records = []
    violated = []
    for phase, (cue, (new, calibration, support)) in enumerate(zip(phases[1:], stream[1:]), start=1):
        for block in range(cfg["blocks"]):
            end = candidate_update(net, params, new, support, block, cfg,
                                   method == "uniform_replay", rng, device)
            if method in ("full", "uniform_replay"):
                params = end
                continue
            base = flatten(params).detach()
            proposed = flatten(end).detach() - base
            if method in ("scale_90", "scale_75"):
                applied = proposed * (int(method.split("_")[-1]) / 100)
            else:
                adapt = condition(net, params, base, proposed, calibration, block, cfg)
                strategy = "propagate" if method == "propagate_blind" else method
                if special and strategy in ("viability", "path_ranking", "scale_viability", "adaptive"):
                    mode = "viability" if strategy == "scale_viability" else strategy
                    applied, residual = special(net, params, proposed, support, adapt, cfg, mode)
                    if strategy == "scale_viability":
                        n = cfg["current_calibration"]
                        x, a, c, target = batch_data(calibration, block * n, n)

                        def loss(direction):
                            forecast = functional_call(net, unpack(base + direction, params), (x, a, c))
                            return (forecast - target).square().mean().item()

                        with torch.no_grad():
                            aim = loss(applied)
                            scale = min(np.linspace(0, 1, 21), key=lambda value: abs(loss(proposed * value) - aim))
                            applied, residual = proposed * scale, 0.0
                else:
                    cost_args = {"cost_fn": task_cost} if task_cost else {}
                    applied, residual = change_vector(net, params, proposed, support, strategy, cfg,
                                                      adapt, check_labels=method != "propagate_blind",
                                                      **cost_args)
                violated.append(residual)
            params = {key: val.detach().requires_grad_()
                      for key, val in unpack(base + applied, params).items()}
        visited = list(dict.fromkeys(phases[:phase + 1]))
        old = [value for value in visited if value != cue]
        with torch.no_grad():
            cost_args = {"cost_fn": task_cost} if task_cost else {}
            old_regret = [decision_metrics(net, params, test[value], **cost_args)[0]["regret"] for value in old]
            x, a, c, target = batch_data(test[cue], 0, cfg["heldout_per_regime"])
            mse = (functional_call(net, params, (x, a, c)) - target).square().mean().item()
            current_regret = decision_metrics(net, params, test[cue], **cost_args)[0]["regret"]
        record = {"phase": phase, "cue": cue, "old_regret": float(np.mean(old_regret)),
                  "new_mse": mse, "new_regret": current_regret, "stored_groups": len(support[0])}
        records.append(record)
    with torch.no_grad():
        if terminal:
            final = terminal(net, params, family, old, seed * 4221 + 177, device)
        else:
            final = mpc(net, params, family, old, seed * 4221 + 177, device, cfg=cfg)
    metrics = {key: float(np.mean([r[key] for r in records]))
               for key in ("old_regret", "new_mse", "new_regret")}
    return {"stages": records, **metrics, **final, "final_old_regret": records[-1]["old_regret"],
            "max_projection_residual": max(violated, default=0.0),
            "wall_seconds": time.perf_counter() - start}


def trial(family, width, seed, cfg, device):
    torch.manual_seed(seed * 313 + 137)
    net = StepModel(width).to(device)
    params = dict(net.named_parameters())
    stream, test = build_stream(family, seed, cfg, device)
    b = cfg["batch"]
    for i in range(cfg["train_steps"]):
        params = step(net, params, stream[0][0], i * b, b, cfg["lr"])
    return {method: simulate_method(net, params, stream, test, family, seed,
                                     method, cfg, device) for method in METHODS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, choices=(128, 256), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--variant", choices=("default", "gram"), default="default")
    args = parser.parse_args()
    torch.set_num_threads(2)
    suffix = "" if args.variant == "default" else "-" + args.variant
    root = Path("runs") / f"C07-continual-{args.width}{suffix}"
    root.mkdir(parents=True, exist_ok=False)
    sources = {name: Path(__file__).with_name(name).read_bytes()
               for name in ("run.py", "propagation.py", "protection.py", "adaptation.py", "continual.py")}
    for name, content in sources.items():
        (root / name).write_bytes(content)
    (root / "plan.md").write_bytes(Path("configs/continual.md").read_bytes())
    for family, seed in itertools.product(CONFIG["families"], SEEDS):
        path = root / f"{family}-{seed}"
        path.mkdir()
        write_json(path / "config.json", {**CONFIG, "device": args.device, "width": args.width,
                                         "seed": seed, "family": family, "phases": PHASES,
                                         "methods": METHODS})
        meta = {"command": sys.argv, "sources": {k: hashlib.sha256(v).hexdigest()
                                                for k, v in sources.items()},
                "status": "running", "torch": torch.__version__, "python": sys.version,
                "numpy": np.__version__, "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                "started": datetime.now(timezone.utc).isoformat()}
        write_json(path / "metadata.json", meta)
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            metrics = trial(family, args.width, seed, CONFIG, args.device)
            write_json(path / "metrics.json", {"methods": metrics,
                       "cuda_peak_allocated": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
            meta["status"] = "ok"
            print(path.name, {k: [round(r[x], 5) for x in ("old_regret", "new_mse", "mpc_final")]
                              for k, r in metrics.items()}, flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(path / "metadata.json", meta)


if __name__ == "__main__":
    main()
