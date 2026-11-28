"""Sustained failure-risk constraints under sequential changes in two control tasks."""

import argparse
from datetime import datetime, timezone
from functools import partial
import hashlib
import itertools
from pathlib import Path
import sys

import torch

import balance
import cartpole
from continual import CONFIG as BASE, build_stream, simulate_method
from propagation import StepModel, step
from run import write_json


SEEDS = [557, 563, 569, 571, 577, 587]
PHASES = [-0.8, -0.35, 0.05, 0.6, -0.8, 0.85]
METHODS = ("full", "scale_viability", "uniform_replay", "mse", "propagate",
           "path_ranking", "viability")
CONFIG = {**BASE, "blocks": 6, "mpc_steps": 24, "width": 128}


def attempt(family, seed, cfg, device):
    if family == "inverted_pendulum":
        source, objective, control = balance.sample, balance.endpoint_cost, balance.control
        select = balance.select_and_project
    else:
        source, objective, control = cartpole.sample, cartpole.endpoint, cartpole.control
        select = partial(balance.select_and_project, risk_fn=cartpole.risk, cost_fn=cartpole.cost)
    torch.manual_seed(seed * 313 + 137)
    net = StepModel(cfg["width"]).to(device)
    params = dict(net.named_parameters())
    stream, test = build_stream(family, seed, cfg, device, source=source, phases=PHASES)
    b = cfg["batch"]
    for i in range(cfg["train_steps"]):
        params = step(net, params, stream[0][0], i * b, b, cfg["lr"])
    return {method: simulate_method(net, params, stream, test, family, seed, method, cfg,
                                    device, phases=PHASES, task_cost=objective,
                                    terminal=control, special=select) for method in METHODS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("runs/C13-continual-viability")
    root.mkdir(parents=True, exist_ok=False)
    names = ("run.py", "propagation.py", "protection.py", "adaptation.py", "continual.py",
             "balance.py", "cartpole.py", "continual_viability.py")
    sources = {name: Path(__file__).with_name(name).read_bytes() for name in names}
    for name, content in sources.items():
        (root / name).write_bytes(content)
    (root / "plan.md").write_bytes(Path("configs/continual_viability.md").read_bytes())
    for family, seed in itertools.product(("inverted_pendulum", "cartpole"), SEEDS):
        path = root / f"{family}-{seed}"
        path.mkdir()
        write_json(path / "config.json", {**CONFIG, "seed": seed, "family": family, "device": args.device,
                                         "phases": PHASES, "methods": METHODS})
        meta = {"status": "running", "command": sys.argv, "torch": torch.__version__,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                "sources": {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
                "started": datetime.now(timezone.utc).isoformat()}
        write_json(path / "metadata.json", meta)
        try:
            counts = attempt(family, seed, CONFIG, args.device)
            write_json(path / "metrics.json", {"methods": counts})
            meta["status"] = "ok"
            print(path.name, {k: [round(v[x], 5) for x in ("old_regret", "new_mse", "mpc_final")]
                              for k, v in counts.items()}, flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(path / "metadata.json", meta)


if __name__ == "__main__":
    main()
