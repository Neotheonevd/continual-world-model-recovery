"""Check whether an oracle revelation after shared actions can recover feasibility."""

from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog

import balance
import visual_pilot as vp
from visual_action_gap import starts
from visual_identification import GAINS
from run import write_json


SEEDS = (967, 971, 977, 983, 991, 997)
HORIZON = 12
PREFIXES = (12, 4, 2, 1, 0)
COUNT = 64
RADII = (1.0, 0.65, 0.36, 0.20)
STEP = 0.002
LIMIT = 0.20


def angles(env, initial, action):
    balance.load(env, initial)
    return np.asarray([balance.simulate(env, a)[1] for a in action[:, None]])


def trajectories(envs, initial, control):
    return np.stack([angles(env, initial, action) for env, action in zip(envs, control)])


def angle_jacobian(env, initial, control, base):
    perturbation = np.eye(HORIZON) * STEP
    return np.column_stack([(angles(env, initial, control + update) - base) / STEP
                            for update in perturbation])


def solve(envs, initial, prefix, previous, truth):
    # The optimistic case permits different actions after the shared prefix.
    columns = np.stack((np.arange(HORIZON),
                       np.r_[np.arange(prefix), np.arange(HORIZON, 2 * HORIZON - prefix)]))
    n = 2 * HORIZON - prefix
    if truth.max(initial=0) > LIMIT or truth.min(initial=0) < -LIMIT:
        for radius in RADII:
            jac = np.zeros((2, HORIZON, n))
            for i, env in enumerate(envs):
                jac[i][:, columns[i]] = angle_jacobian(env, initial, previous[i], truth[i])
            lhs = jac.reshape(2 * HORIZON, n)
            rhs = np.r_[-truth.flatten(), truth.flatten()]
            matrix = np.column_stack((np.r_[lhs, -lhs], -np.ones(4 * HORIZON)))
            current = np.r_[previous[0], previous[1, prefix:]]
            bounds = np.stack((np.maximum(-radius, -1 - current), np.minimum(radius, 1 - current)), axis=-1)
            result = linprog(np.r_[np.zeros(n), 1.], A_ub=matrix, b_ub=rhs,
                             bounds=[*bounds, (0, None)], method="highs")
            if not result.success:
                raise RuntimeError(result.message)
            proposed = (current + result.x[:-1])[columns]
            measured = trajectories(envs, initial, proposed)
            if np.abs(measured).max() < np.abs(truth).max():
                previous, truth = proposed, measured
            if np.abs(truth).max() <= LIMIT:
                break
    return previous, truth


def trial(seed):
    rng = np.random.default_rng(seed * 17683 + 131)
    envs = [balance.create() for _ in GAINS]
    results = {p: [] for p in PREFIXES}
    try:
        initial = starts(envs[0], rng)[:COUNT]
        for env, gain in zip(envs, GAINS):
            env.model.actuator_gear[:, 0] = 100 * gain
        for state in initial:
            control = np.zeros((2, HORIZON))
            truth = trajectories(envs, state, control)
            for prefix in PREFIXES:
                control, truth = solve(envs, state, prefix, control, truth)
                maximum = np.abs(truth).max()
                separation = abs(truth[0, prefix - 1] - truth[1, prefix - 1]) if prefix else None
                results[prefix].append((maximum, separation))
    finally:
        for env in envs:
            env.close()
    feasible_at_zero = np.asarray([row[0] <= LIMIT for row in results[0]])
    return {str(prefix): {"fraction_jointly_verified": float(np.mean([risk <= LIMIT for risk, _ in rows])),
                          "eligible_individual_oracle": int(feasible_at_zero.sum()),
                          "fraction_not_found_given_oracle": float(np.mean(
                              np.asarray([risk > LIMIT for risk, _ in rows])[feasible_at_zero])),
                          "fraction_verified_and_observably_separated": float(np.mean(
                              [risk <= LIMIT and separation >= 0.008 for risk, separation in rows])) if prefix else None}
            for prefix, rows in results.items()}


def main():
    root = Path("runs/V09-visual-probe-gap")
    root.mkdir(parents=True, exist_ok=False)
    files = ("visual_probe_gap.py", "visual_action_gap.py", "visual_identification.py", "visual_data.py",
             "visual_pilot.py", "balance.py", "cartpole.py", "run.py", "propagation.py", "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/visual_probe_gap.md")
    for seed in SEEDS:
        part = root / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "gains": GAINS, "horizon": HORIZON, "prefixes": PREFIXES,
                                         "count": COUNT, "radii": RADII, "step": STEP, "limit": LIMIT})
        meta = vp.metadata(hashes, "cpu")
        write_json(part / "metadata.json", meta)
        try:
            begin = time.perf_counter()
            output = trial(seed)
            seconds = time.perf_counter() - begin
            write_json(part / "metrics.json", {"comparisons": output, "seconds": seconds})
            meta["status"] = "ok"
            print(seed, {p: r["fraction_not_found_given_oracle"] for p, r in output.items()}, round(seconds, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
