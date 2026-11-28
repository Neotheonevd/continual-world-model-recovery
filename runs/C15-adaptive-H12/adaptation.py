"""Independent check of the adaptation-constrained action-margin projection."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
from pathlib import Path
import sys

import torch

from propagation import costs, rollout
from protection import CONFIG as PROTECTION_CONFIG, trial
from run import transition, write_json


CONFIG = {
    **PROTECTION_CONFIG, "seeds": [83, 89, 97, 101, 103, 107, 109, 113],
    "adaptation_tolerance": 0.05, "mpc_steps": 8, "mpc_horizon": 12,
    "mpc_trials_per_regime": 24, "mpc_candidates": 32, "mpc_iterations": 2,
}


def cem_plan(net, params, states, cues, goals, rng, cfg, task_cost):
    sample_count = cfg["mpc_candidates"]
    horizon = cfg["mpc_horizon"]
    mean = torch.zeros((len(states), 1, horizon, 2), device=states.device)
    sd = torch.ones_like(mean) * 0.68
    expanded_state = states[:, None].expand(-1, sample_count, -1)
    expanded_cue = cues[:, None].expand(-1, sample_count, -1)
    for _ in range(cfg["mpc_iterations"]):
        noise = torch.randn((len(states), sample_count, horizon, 2), generator=rng).to(states.device)
        actions = (mean + sd * noise).clamp(-1, 1)
        endpoint = rollout(net, params, expanded_state, actions, expanded_cue)
        loss = task_cost(endpoint, goals)
        elite_ids = loss.topk(6, largest=False).indices
        elite = actions.gather(1, elite_ids[..., None, None].expand(-1, -1, horizon, 2))
        mean, sd = elite.mean(1, keepdim=True), elite.std(1, keepdim=True).clamp_min(0.12)
    return elite[:, 0, 0]


def mpc(net, params, family, regimes, seed, device, cfg=CONFIG):
    rng = torch.Generator().manual_seed(seed)
    n = cfg["mpc_trials_per_regime"]
    count = n * len(regimes)
    state = (torch.rand((count, 4), generator=rng).to(device) - 0.5) * 1.7
    goals = (torch.rand((count, 2), generator=rng).to(device) - 0.5) * 2
    cues = torch.as_tensor(regimes, device=device).repeat_interleave(n)[:, None]
    trajectory_cost = []
    for _ in range(cfg["mpc_steps"]):
        control = cem_plan(net, params, state, cues, goals, rng, cfg, costs)
        state = transition(family, state, control, cues)
        trajectory_cost.append(costs(state[:, None], goals).mean())
    return {"mpc_final": trajectory_cost[-1].item(),
            "mpc_average": torch.stack(trajectory_cost).mean().item()}


def run_matrix(name, cfg, plan, args, *, runner=trial, files_extra=(), **kwargs):
    root = args.runs / name
    root.mkdir(parents=True, exist_ok=False)
    paths = ("run.py", "propagation.py", "protection.py", "adaptation.py", *files_extra)
    files = {name: Path(__file__).with_name(name).read_bytes() for name in paths}
    for name, content in files.items():
        (root / name).write_bytes(content)
    (root / "plan.md").write_bytes(Path(plan).read_bytes())
    for family, seed in itertools.product(cfg["families"], cfg["seeds"]):
        path = root / f"{family}-{seed}"
        path.mkdir()
        write_json(path / "config.json", {**cfg, "family": family, "seed": seed, "device": args.device})
        meta = {"command": sys.argv, "sources": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                "status": "running", "torch": torch.__version__, "python": sys.version,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                "started": datetime.now(timezone.utc).isoformat()}
        write_json(path / "metadata.json", meta)
        try:
            metrics = runner(family, seed, cfg, args.device, path, **kwargs)
            write_json(path / "metrics.json", metrics)
            meta["status"] = "ok"
            print(path.name, {k: [round(v[x], 5) for x in ("harmful_fraction", "new_mse", "mpc_final")]
                              for k, v in metrics["summary"].items()}, flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(path / "metadata.json", meta)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    return args


if __name__ == "__main__":
    run_matrix("C03-adaptation", CONFIG, "configs/adaptation.md", arguments(), mpc=mpc)
