"""Test coordinate interventions against independently sampled Actor blocks."""

import argparse
import json
from pathlib import Path

import numpy as np

from cw_anchor_data import HORIZON, PERTURBATION, PROBE_STEPS
from cw_feedback import feedback_wrapper
from cw_occupancy_audit import probe
from cw_snapshot import Snapshot
from cw_witness import FINGERPRINT_SCHEME, load_policy, replay_prefix, rollout


TASKS = ["hammer-v1", "push-wall-v1"]
BLOCK = 5
SEED = 20261255
NODES, WEIGHTS = np.polynomial.hermite.hermgauss(16)


def mean_action(moment, high):
    mu, log_std = (np.asarray(value) for value in moment)
    draws = mu + np.sqrt(2) * NODES[:, None] * np.exp(log_std)
    return (WEIGHTS / np.sqrt(np.pi)) @ np.tanh(draws) * high


def finish(env, point, first, reference, noise, step):
    obs = point.restore(env)
    for time in range(step + 1, HORIZON + 1):
        act = first if time <= step + BLOCK else reference
        obs, _, done, info = env.step(act(obs, noise[time - 1]).numpy())
        if info["success"]:
            return time, time - step
        if done:
            return None, time - step
    return None, HORIZON - step


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--updated", type=Path, required=True)
    parser.add_argument("--scenario-seed", type=int, default=SEED)
    parser.add_argument("--scenarios", type=int, default=96)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.scenarios < 1:
        parser.error("choose an unused output path and positive scenario count")
    env = feedback_wrapper(envs.get_single_env(TASKS[0], 0, len(TASKS)), envs.MW_OBS_LEN)
    old, old_moments, old_source = load_policy(args.reference, env, TASKS, args.checkpoint)
    new, new_moments, new_source = load_policy(args.updated, env, TASKS)
    rng = np.random.default_rng(args.scenario_seed)
    scenes = rng.choice(2**31, args.scenarios, replace=False)
    records, used_steps = [], 0
    shape = (HORIZON, env.action_space.shape[0])
    try:
        for index, scene in enumerate(scenes, 1):
            noise = rng.standard_normal((4, *shape), dtype=np.float32)
            trace = rollout(env, new, scene, noise[0], HORIZON, PROBE_STEPS)
            actions, states, first = trace
            used_steps += HORIZON
            for step in PROBE_STEPS:
                if first is not None and first <= step:
                    continue
                basis, steps = probe(env, old, old_moments, scene, noise[1], trace, step)
                used_steps += steps
                if basis["reference_first"] is None:
                    continue
                obs = replay_prefix(env, scene, actions, states, step)
                used_steps += step
                point = Snapshot.capture(env, obs)
                delta = mean_action(new_moments(obs), env.action_space.high)
                delta -= mean_action(old_moments(obs), env.action_space.high)
                hit = []
                for draws in noise[2:]:
                    times = []
                    for actor in (old, new):
                        value, steps = finish(env, point, actor, old, draws, step)
                        times.append(value)
                        used_steps += steps
                    hit.append(times)
                records.append(dict(scene_seed=int(scene), step=step, probe_reference=basis["reference_first"],
                                    probe_times=basis["perturbation_success_times"], action_delta=delta.tolist(),
                                    paired_first_success=hit, state_sha256=states[step]))
            if index % 24 == 0:
                print(f"Audited {index}/{len(scenes)} scenes with {used_steps} simulator steps.", flush=True)
    finally:
        env.close()
    result = dict(reference=old_source, updated=new_source, scenario_seed=args.scenario_seed,
                  task=TASKS[0], scenes=scenes.tolist(),
                  horizon=HORIZON, block=BLOCK, probes=PROBE_STEPS, coordinate_offset=PERTURBATION,
                  environment_steps=used_steps, fingerprint_scheme=FINGERPRINT_SCHEME, records=records)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
