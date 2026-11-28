"""Test a guard choice based on historical terminal-state false negatives."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
from pathlib import Path
import sys

import torch

import balance
import cartpole
from continual import build_stream, simulate_method
from continual_viability import CONFIG, PHASES
from propagation import StepModel, step
from protection import change_vector
from run import write_json


SEEDS = [641, 643, 647, 653, 659, 661]
METHODS = ("full", "scale_viability", "propagate", "viability", "adaptive")
LIMIT = 0.10


def miss_rate(path):
    seen_failure = path.amax(-1) > 1.0
    endpoint_safe = path[..., -1] <= 1.0
    denominator = int(endpoint_safe.sum())
    return (float((seen_failure & endpoint_safe).sum()) / denominator
            if denominator else None)


def truncate(batch, horizon):
    states, actions, cue, goal = batch
    return states[:, :, :horizon + 1], actions[:, :, :horizon], cue, goal


def run(family, horizon, seed, cfg, device):
    if family == "inverted_pendulum":
        env = balance
        objective, risk, cost = env.endpoint_cost, env.path_risk, env.path_cost

        def physical(paths):
            return (paths[..., 1] / 0.2).abs()
    else:
        env = cartpole
        objective, risk, cost = env.endpoint, env.risk, env.cost
        physical = env.violation
    env.CONFIG["mpc_horizon"] = horizon
    torch.manual_seed(seed * 313 + 137)
    model = StepModel(cfg["width"]).to(device)
    initial = dict(model.named_parameters())
    raw_stream, test = build_stream(family, seed, cfg, device, source=env.sample, phases=PHASES)
    warmup = raw_stream[0][0]
    for i in range(cfg["train_steps"]):
        initial = step(model, initial, warmup, i * cfg["batch"], cfg["batch"], cfg["lr"])
    stream = [(data, cal, truncate(old, horizon) if old else None) for data, cal, old in raw_stream]
    per_phase = {id(old): miss_rate(physical(old[0][:, :, 1:])) for _, _, old in stream if old}

    def adaptive(model, params, delta, support, bound, cfg, mode):
        frequency = per_phase[id(support)]
        use_terminal = mode == "adaptive" and frequency is not None and frequency <= LIMIT
        if use_terminal:
            return change_vector(model, params, delta, support, "propagate", cfg, bound, objective)
        return balance.select_and_project(model, params, delta, support, bound, cfg, "viability",
                                          risk_fn=risk, cost_fn=cost)

    methods = {method: simulate_method(model, initial, stream, test, family, seed, method,
                                       cfg, device, phases=PHASES, terminal=env.control,
                                       task_cost=objective, special=adaptive) for method in METHODS}
    return {"methods": methods, "miss_rates": list(per_phase.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    for horizon in (6, 12):
        root = Path("runs") / f"C15-adaptive-H{horizon}"
        root.mkdir(parents=True, exist_ok=False)
        names = ("adaptive_horizon.py", "continual_viability.py", "continual.py", "run.py",
                 "propagation.py", "protection.py", "adaptation.py", "balance.py", "cartpole.py")
        files = {name: Path(__file__).with_name(name).read_bytes() for name in names}
        for name, content in files.items():
            (root / name).write_bytes(content)
        (root / "plan.md").write_bytes(Path("configs/adaptive_horizon.md").read_bytes())
        for family, seed in itertools.product(("inverted_pendulum", "cartpole"), SEEDS):
            output = root / f"{family}-{seed}"
            output.mkdir()
            write_json(output / "config.json", {**CONFIG, "family": family, "seed": seed,
                                                "phases": PHASES, "device": args.device,
                                                "planning_horizon": horizon, "guard_switch_limit": LIMIT})
            meta = {"status": "running", "command": sys.argv,
                    "sources": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                    "torch": torch.__version__, "started": datetime.now(timezone.utc).isoformat()}
            write_json(output / "metadata.json", meta)
            try:
                data = run(family, horizon, seed, CONFIG, args.device)
                write_json(output / "metrics.json", data)
                meta["status"] = "ok"
                print(f"H{horizon} {output.name}", data["miss_rates"],
                      {k: round(v["mpc_final"], 4) for k, v in data["methods"].items()}, flush=True)
            except Exception as error:
                meta.update(status="error", error=repr(error))
                raise
            finally:
                meta["ended"] = datetime.now(timezone.utc).isoformat()
                write_json(output / "metadata.json", meta)


if __name__ == "__main__":
    main()
