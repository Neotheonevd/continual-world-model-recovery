"""Calibrate practical bounds on harmful action changes without a long oracle."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

import audit_irreversibility as ai
import audit_reachability as reach
import audit_recovery as ar
import cartpole
from run import write_json
import visual_data as vd
import visual_pilot as vp


SEEDS = (1361, 1367, 1373, 1381)
HORIZONS = (3, 6, 9)
NAME = "cartpole"


def pool_witnesses(ports, cues, states, pool):
    n, choices, horizon = pool.shape
    outcomes = ai.fixed_plan_outcomes(ports, np.repeat(cues, choices), np.repeat(states, choices, axis=0),
                                     np.ones(n * choices, dtype=bool), pool.reshape(-1, horizon))
    successes = outcomes.reshape(n, choices)
    first = pool[..., 0] > 0
    return np.column_stack(((successes & ~first).any(axis=-1), (successes & first).any(axis=-1)))


def measure(ports, eye, model, params, device, snapshot, seed):
    t, side, history, past, cues = snapshot
    n = len(history)
    states = history[:, -1]
    tested = np.ones(n, dtype=bool)
    bank = reach.draws(torch.Generator().manual_seed(seed + 19), n, device)
    pairs = [ar.pick(model, params, NAME, eye, device, history, past, bank, (i, i)) for i in range(2)]
    chosen = np.column_stack([(pool[np.arange(n), index, 0] > 0).astype(int) for pool, index in pairs])
    true_set = ai.feasible(ports, cues, states, tested, ai.HORIZON)
    recovered = reach.continuation(ports, model, params, eye, device, history, past, cues, seed + 377)
    extended = recovered.copy()
    for pool, _ in pairs:
        extended |= pool_witnesses(ports, cues, states, pool)
    if (extended & ~true_set).any():
        raise AssertionError("Reference witnesses must be sound lower bounds")
    a, b = np.take_along_axis(true_set, chosen, axis=-1).T
    truth = a & ~b
    result = {"time": t, "source": side, "queries": n, "true_harm": int(truth.sum()),
              "extra_witnesses": int((extended & ~recovered).sum()), "bounds": {}}
    for horizon in HORIZONS:
        cap = ai.feasible(ports, cues, states, tested, horizon)
        u, v = np.take_along_axis(cap, chosen, axis=-1).T
        for name, lower in (("reference", recovered), ("union", extended)):
            p, q = np.take_along_axis(lower, chosen, axis=-1).T
            different = chosen[:, 0] != chosen[:, 1]
            low = p & ~v
            high = u & ~q & different
            if (low & ~truth).any() or (truth & ~high).any():
                raise AssertionError("Bound must cover each trial, independently of aggregation")
            result["bounds"][f"{name}_{horizon}"] = [int(low.sum()), int(high.sum())]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eye", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    eye = vd.Eye().to(args.device)
    eye.load_state_dict(torch.load(args.eye, map_location=args.device, weights_only=True))
    eye.requires_grad_(False).eval()
    root = Path("runs/Q04-reachability-bounds")
    root.mkdir(parents=True, exist_ok=False)
    files = ("audit_bounds.py", "audit_irreversibility.py", "audit_reachability.py", "audit_recovery.py",
             "visual_pilot.py", "visual_data.py", "visual_continual.py", "balance.py", "cartpole.py", "continual.py",
             "run.py", "propagation.py", "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/audit_bounds.md")
    for seed in SEEDS:
        part = root / str(seed)
        part.mkdir()
        meta = vp.metadata(hashes, args.device)
        write_json(part / "config.json", {"seed": seed, "family": NAME, "horizons": HORIZONS, "target_horizon": ai.HORIZON,
                                         "eye": str(args.eye), "planning": ar.CFG})
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        ports = [cartpole.create(cue) for cue in ar.OLD]
        try:
            accuracy = reach.verify(ports, seed)
            model, warm, adapted, _ = ar.train(NAME, seed, eye, args.device)
            params = (warm, adapted["ft"])
            anchors = reach.get_snapshots(ports, model, params, eye, args.device, seed * 72817 + 181)
            rows = [measure(ports, eye, model, params, args.device, anchor, seed * 11093 + 31 * i)
                    for i, anchor in enumerate(anchors)]
            elapsed = time.perf_counter() - started
            write_json(part / "metrics.json", {"snapshots": rows, "simulator_max_error": accuracy, "seconds": elapsed})
            meta["status"] = "ok"
            keys = ("queries", "true_harm", "extra_witnesses")
            summary = {k: sum(r[k] for r in rows) for k in keys}
            print(seed, summary, round(elapsed, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            for env in ports:
                env.close()
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
