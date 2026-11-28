"""Repeat the recovery audit in the state-visible continual learning setup."""

import argparse
from datetime import datetime, timezone
from functools import partial
import itertools
from pathlib import Path
import time

import numpy as np
import torch

import audit_recovery as ar
import balance
import cartpole
from continual import build_stream, simulate_method
from continual_viability import CONFIG, PHASES
from propagation import StepModel, step
from run import write_json
import visual_pilot as vp


SEEDS = (1277, 1279, 1283, 1289, 1291, 1297)
METHODS = ("full", "scale_viability", "viability")


def learned_models(family, seed, device):
    source, objective = ((balance.sample, balance.endpoint_cost) if family == "inverted_pendulum"
                         else (cartpole.sample, cartpole.endpoint))
    select = (balance.select_and_project if family == "inverted_pendulum" else
              partial(balance.select_and_project, risk_fn=cartpole.risk, cost_fn=cartpole.cost))
    torch.manual_seed(seed * 313 + 137)
    model = StepModel(CONFIG["width"]).to(device)
    params = dict(model.named_parameters())
    stream, test = build_stream(family, seed, CONFIG, device, source=source, phases=PHASES)
    for i in range(CONFIG["train_steps"]):
        params = step(model, params, stream[0][0], i * CONFIG["batch"], CONFIG["batch"], CONFIG["lr"])
    final = {"old": params}
    records = {}
    for method in METHODS:
        def capture(_net, weights, _family, _old, _seed, _device):
            final[method] = weights
            return {}

        records[method] = simulate_method(model, params, stream, test, family, seed, method, CONFIG,
                                          device, phases=PHASES, task_cost=objective, terminal=capture,
                                          special=select)
    return model, final, records


@torch.no_grad()
def picker(model, params, family, device, history, _, draws, pair, cues):
    state = torch.as_tensor(history[:, -1], dtype=torch.float32, device=device)
    context = torch.as_tensor(cues[:, None], dtype=torch.float32, device=device)
    cost = balance.path_cost if family == "inverted_pendulum" else cartpole.cost
    first, last = pair
    pool, selected = balance.plan(model, params[first], state, context, None, ar.CFG, cost,
                                  discrete=family == "cartpole", draws=draws, return_pool=True)
    if first != last:
        k = pool.shape[1]
        predictions = balance.path(model, params[last], state[:, None].expand(-1, k, -1), pool,
                                    context[:, None].expand(-1, k, -1))
        selected = cost(predictions).topk(6, largest=False).indices[:, 0]
    return pool[..., 0].cpu().numpy(), selected.cpu().numpy()


def trial(family, seed, device):
    model, final, records = learned_models(family, seed, device)
    n = 2 * ar.CFG["mpc_trials_per_regime"]
    random = np.random.default_rng(seed * 49429 + 59)
    x = balance.start_states(n, random) if family == "inverted_pendulum" else cartpole.initial(n, random)
    starts = (np.repeat(x[:, None], 2, axis=1), np.zeros((n, 1)), [PHASES[0]] * n)
    audits = {}
    for a, b in (("old", "full"), ("scale_viability", "viability")):
        weights = (final[a], final[b])
        audits[f"{a}_to_{b}"] = ar.audit(family, seed * 77023 + 91, None, device, model, weights, starts=starts,
                                         picker=partial(picker, model, weights, family, device))
    return {"training": records, "audits": audits}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("runs/Q02-state-recovery")
    root.mkdir(parents=True, exist_ok=False)
    files = ("audit_state.py", "audit_recovery.py", "continual_viability.py", "visual_pilot.py", "visual_data.py",
             "visual_continual.py", "balance.py", "cartpole.py", "continual.py", "run.py", "propagation.py",
             "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/audit_state.md")
    for family, seed in itertools.product(vp.FAMILIES, SEEDS):
        part = root / f"{family}-{seed}"
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "family": family, "phases": PHASES, "known_dynamics": True,
                                         "training": CONFIG, "audit": ar.CFG, "cuts": ar.CUTS})
        meta = vp.metadata(hashes, args.device)
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        try:
            rows = trial(family, seed, args.device)
            wall = time.perf_counter() - started
            write_json(part / "metrics.json", {**rows, "seconds": wall})
            meta["status"] = "ok"
            print(part.name, {k: [round(r["net_update_failure"], 4), round(r["delta_disagreement"], 4)]
                              for k, r in rows["audits"].items()}, round(wall, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
