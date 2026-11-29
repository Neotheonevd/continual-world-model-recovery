"""Measure recovery labels on states visited before and after a CW update."""

import argparse
import json
from pathlib import Path

import numpy as np

from cw_anchor_data import HORIZON, PERTURBATION, PROBE_STEPS, run_perturbation
from cw_feedback import feedback_wrapper
from cw_snapshot import Snapshot
from cw_witness import FINGERPRINT_SCHEME, load_policy, replay_prefix, rollout


def probe(env, reference, moments, scene, draws, trace, step):
    actions, states, _ = trace
    obs = replay_prefix(env, scene, actions, states, step)
    point = Snapshot.capture(env, obs)
    mean, log_std = (value.numpy().tolist() for value in moments(obs))
    finish = run_perturbation(env, reference, draws, scene, actions, states, step, lambda command: None, 1,
                              independent_start=True, snapshot=point)
    steps = HORIZON if finish is None else finish
    trials = []
    if finish is not None:
        for index in range(env.action_space.shape[0]):
            for delta in (-PERTURBATION, PERTURBATION):
                def shift(command):
                    command[index] = np.clip(command[index] + delta, env.action_space.low[index],
                                             env.action_space.high[index])

                hit = run_perturbation(env, reference, draws, scene, actions, states, step, shift, 5,
                                       independent_start=True, snapshot=point)
                trials.append(hit)
                steps += (HORIZON if hit is None else hit) - step
    return dict(observation=obs.tolist(), reference_mu=mean, reference_log_std=log_std, reference_first=finish,
                perturbation_success_times=trials, state_sha256=states[step]), steps


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--updated", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    tasks = ["hammer-v1", "push-wall-v1"]
    env = feedback_wrapper(envs.get_single_env(tasks[0], 0, len(tasks)), envs.MW_OBS_LEN)
    old, moments, old_source = load_policy(args.reference, env, tasks, args.checkpoint)
    new, _, new_source = load_policy(args.updated, env, tasks)
    rng = np.random.default_rng(20261245)
    seeds = rng.choice(2 ** 31, 96, replace=False)
    steps, records = 0, []
    shape = (HORIZON, env.action_space.shape[0])
    try:
        for index, scene in enumerate(seeds, 1):
            prefix = rng.standard_normal(shape, dtype=np.float32)
            continuation = rng.standard_normal(shape, dtype=np.float32)
            traces = {name: rollout(env, actor, scene, prefix, HORIZON, PROBE_STEPS)
                      for name, actor in (("reference", old), ("updated", new))}
            if traces["reference"][1][0] != traces["updated"][1][0]:
                raise ValueError("The prefix policies were evaluated on different scenarios")
            steps += HORIZON * len(traces)
            decisions = {}
            for step in PROBE_STEPS:
                if any(finish is not None and finish <= step for _, _, finish in traces.values()):
                    continue
                pair = {}
                for name, trace in traces.items():
                    pair[name], used = probe(env, old, moments, scene, continuation, trace, step)
                    steps += used
                decisions[str(step)] = pair
            records.append(dict(scene_seed=int(scene), decisions=decisions))
            if index % 24 == 0:
                print(f"Audited {index}/{len(seeds)} scenes with {steps} actual steps so far.", flush=True)
    finally:
        env.close()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(reference=old_source, updated=new_source, task=tasks[0], scenario_seed=20261245, horizon=HORIZON,
                       probes=PROBE_STEPS, records=records, environment_steps=steps,
                       fingerprint_scheme=FINGERPRINT_SCHEME), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
