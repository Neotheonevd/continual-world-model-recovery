"""Separate ambiguous trajectory labels from an actual finite-bank planning gap."""

from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

import balance
import visual_data as vd
import visual_pilot as vp
from visual_identification import GAINS
from run import write_json


SEEDS = (919, 929, 937, 941, 947, 953)
HORIZONS = (6, 12)
COUNTS = (65, 193)
HISTORIES = 128


def starts(env, rng):
    valid = []
    for state in vd.start("inverted_pendulum", rng, HISTORIES * 3):
        balance.load(env, state)
        history = [state, *(balance.simulate(env, np.zeros(1)) for _ in range(vd.HISTORY))]
        if vd.failed("inverted_pendulum", np.asarray(history)).any():
            continue
        valid.append(history[-1])
        if len(valid) == HISTORIES:
            return valid
    raise RuntimeError("Insufficient viable starting histories")


def candidates(rng):
    controls = np.empty((COUNTS[-1], HORIZONS[-1], 1))
    controls[:17, :, 0] = np.linspace(-1, 1, 17)[:, None]
    levels = rng.uniform(-1, 1, (COUNTS[-1] - 17, 2))
    split = rng.integers(1, HORIZONS[-1], len(levels))
    first = np.arange(HORIZONS[-1])[None] < split[:, None]
    controls[17:, :, 0] = np.where(first, levels[:, :1], levels[:, 1:])
    return controls


def maxima(env, initial, actions):
    maximum = np.empty((len(initial), len(actions), len(HORIZONS)))
    for i, state in enumerate(initial):
        for j, control in enumerate(actions):
            balance.load(env, state)
            largest = 0.0
            for k, action in enumerate(control, start=1):
                largest = max(largest, abs(balance.simulate(env, action)[1]))
                if k in HORIZONS:
                    maximum[i, j, HORIZONS.index(k)] = largest
    return maximum


def summarize(risks, count, horizon_index):
    low, high, mean = risks[:, :, :count, horizon_index]
    failures = np.stack((low > 0.20, high > 0.20))
    expected = failures.mean(axis=0)
    informed = failures.all(axis=-1).mean(axis=0)
    ambiguous = expected.min(axis=-1)
    gap = ambiguous - informed
    both_separately_viable = ~failures.all(axis=-1).any(axis=0)
    no_common_action = failures.any(axis=0).all(axis=-1)
    incompatible = both_separately_viable & no_common_action
    if not np.array_equal(gap, 0.5 * incompatible):
        raise AssertionError("Viability gap identity failed")
    selected = mean.argmin(axis=-1)
    with_mean = np.take_along_axis(expected, selected[:, None], axis=-1)[:, 0]
    return {"oracle_failure": float(informed.mean()), "bayes_failure": float(ambiguous.mean()),
            "ambiguity_gap": float(gap.mean()), "incompatible": float(incompatible.mean()),
            "mean_dynamics_failure": float(with_mean.mean()),
            "mean_model_excess": float((with_mean - ambiguous).mean()),
            "label_disagreement": float((failures[0] != failures[1]).mean()),
            "any_disagreement": float((failures[0] != failures[1]).any(axis=-1).mean())}


def run(seed):
    rng = np.random.default_rng(seed * 60101 + 93)
    env = balance.create()
    try:
        initial = starts(env, rng)
        actions = candidates(rng)
        measurements = []
        for gain in (*GAINS, np.mean(GAINS)):
            env.model.actuator_gear[:, 0] = 100 * gain
            measurements.append(maxima(env, initial, actions))
    finally:
        env.close()
    risks = np.stack(measurements)
    return {f"H{horizon}_K{count}": summarize(risks, count, index)
            for index, horizon in enumerate(HORIZONS) for count in COUNTS}


def main():
    torch.set_num_threads(1)
    root = Path("runs/V07-visual-action-gap")
    root.mkdir(parents=True, exist_ok=False)
    files = ("visual_action_gap.py", "visual_identification.py", "visual_data.py", "visual_pilot.py",
             "balance.py", "cartpole.py", "run.py", "propagation.py", "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/visual_action_gap.md")
    for seed in SEEDS:
        part = root / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "gains": GAINS, "horizons": HORIZONS,
                                         "candidate_counts": COUNTS, "histories": HISTORIES})
        meta = vp.metadata(hashes, "cpu")
        write_json(part / "metadata.json", meta)
        try:
            start = time.perf_counter()
            result = run(seed)
            record = {"comparisons": result, "seconds": time.perf_counter() - start}
            write_json(part / "metrics.json", record)
            meta["status"] = "ok"
            print(seed, result["H12_K193"], round(record["seconds"], 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
