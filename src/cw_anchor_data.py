"""Collect paired old-policy anchors using verified action interventions."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from cw_feedback import feedback_wrapper
from cw_witness import FINGERPRINT_SCHEME, load_policy, replay_prefix, reset_protocol, rollout


HORIZON = 100
PROBE_STEPS = (20, 40, 60, 80)
PERTURBATION = 0.8


def run_perturbation(env, act, noise, scene, actions, states, step, modify, duration, independent_start=False,
                     snapshot=None):
    obs = replay_prefix(env, scene, actions, states, step) if snapshot is None else snapshot.restore(env)
    command = act(obs, noise[step]).numpy() if independent_start else actions[step].copy()
    for time in range(step + 1, HORIZON + 1):
        if time <= step + duration:
            modify(command)
        obs, _, done, info = env.step(command)
        if info["success"]:
            return time
        if done or time == HORIZON:
            break
        command = act(obs, noise[time]).numpy()
    return None


def intervene(env, act, noise, scene, actions, states, step, index, delta, duration, snapshot=None):
    def shift(command):
        command[index] = np.clip(command[index] + delta, env.action_space.low[index], env.action_space.high[index])

    return run_perturbation(env, act, noise, scene, actions, states, step, shift, duration, snapshot=snapshot)


def match(rows, sampler, criterion):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(row["step"], (row["reference_first"] - 1) // 10)].append(index)
    selected = []
    for key, indices in sorted(groups.items()):
        shuffled = sampler.permutation(indices).tolist()
        if criterion == "failure":
            sensitive = sorted((i for i in shuffled if rows[i]["failures"] >= 2),
                               key=lambda i: rows[i]["failures"], reverse=True)
            stable = [i for i in shuffled if rows[i]["failures"] == 0]
            selected.extend((key, exposed, control) for exposed, control in zip(sensitive, stable))
        else:
            ranked = sorted(shuffled, key=lambda i: rows[i]["mean_delay"])
            for index in range(len(ranked) // 2):
                control, exposed = ranked[index], ranked[-index - 1]
                high, low = rows[exposed]["mean_delay"], rows[control]["mean_delay"]
                if high < 2 or high - low < 2:
                    break
                selected.append((key, exposed, control))
    return selected


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path)
    parser.add_argument("--task-list", nargs="+", required=True)
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--scenario-seed", type=int, required=True)
    parser.add_argument("--scenarios", type=int, required=True)
    parser.add_argument("--probe-steps", type=int, nargs="+", default=PROBE_STEPS)
    parser.add_argument("--intervention-steps", type=int, default=1)
    parser.add_argument("--criterion", choices=("failure", "delay"), default="failure")
    parser.add_argument("--snapshot", action="store_true", help="use audited same-scene snapshots on CW2 tasks")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.out.with_suffix(".npz")
    probes = args.probe_steps
    if (not 0 <= args.task_index < len(args.task_list) or args.scenarios <= 0
            or list(probes) != sorted(set(probes)) or min(probes) < 1
            or not 0 < args.intervention_steps <= HORIZON - max(probes) or args.out.exists() or dataset.exists()):
        parser.error("choose a valid task, scenario count, intervention length, and a new output prefix")

    base_env = envs.get_single_env(args.task_list[args.task_index], args.task_index, len(args.task_list))
    env = feedback_wrapper(base_env, envs.MW_OBS_LEN)
    capture = None
    if args.snapshot:
        from cw_snapshot import Snapshot, TASKS

        if env.name not in TASKS:
            parser.error("snapshot replay was verified only for Hammer and Push Wall")
        capture = Snapshot.capture
    act, moments, source = load_policy(args.reference, env, args.task_list, args.reference_checkpoint)
    if not source["feedback"]:
        raise ValueError("The reference must use the feedback actor inputs")
    sampler = np.random.default_rng(args.scenario_seed)
    scenes = sampler.choice(2 ** 31, args.scenarios, replace=False)
    interventions = [(index, signed) for index in range(env.action_space.shape[0])
                     for signed in (-PERTURBATION, PERTURBATION)]
    rows, observations, means, log_stds = [], [], [], []
    ref_successes, steps = 0, dict(reference=0, replay=0, intervention=0)
    avoided_prefix_steps = 0
    for scene in scenes:
        noise = sampler.standard_normal((HORIZON, env.action_space.shape[0]), dtype=np.float32)
        actions, states, first = rollout(env, act, scene, noise, HORIZON, probes)
        steps["reference"] += HORIZON
        if first is None:
            continue
        ref_successes += 1
        for step in probes:
            if step >= first:
                continue
            observation = replay_prefix(env, scene, actions, states, step)
            steps["replay"] += step
            mean, log_std = moments(observation)
            snapshot = capture(env, observation) if capture else None
            outcomes = []
            for index, delta in interventions:
                hit = intervene(env, act, noise, scene, actions, states, step, index, delta, args.intervention_steps,
                                snapshot=snapshot)
                outcomes.append(hit)
                steps["intervention"] += HORIZON if hit is None else hit
                if snapshot is not None:
                    steps["intervention"] -= step
                    avoided_prefix_steps += step
            delay = sum((HORIZON + 1 if hit is None else hit) - first for hit in outcomes) / len(outcomes)
            rows.append(dict(scene_seed=int(scene), step=step, reference_first=first, mean_delay=delay,
                             perturbation_success_times=outcomes, failures=outcomes.count(None),
                             state_sha256=states[step]))
            observations.append(observation)
            means.append(mean.numpy())
            log_stds.append(log_std.numpy())
    env.close()

    pairs = match(rows, sampler, args.criterion)
    selections = np.asarray([(risk, control) for _, risk, control in pairs], dtype=np.int32).reshape((-1, 2))
    unique_scenes = [len({rows[i]["scene_seed"] for i in selections[:, arm]}) for arm in range(2)]
    source_matches = len(pairs) >= 24 and min(unique_scenes) >= 12
    digest = None
    if source_matches:
        np.savez_compressed(dataset, observations=np.asarray(observations, dtype=np.float32)[selections],
                            means=np.asarray(means, dtype=np.float32)[selections],
                            log_stds=np.asarray(log_stds, dtype=np.float32)[selections])
        digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    result = dict(source=source, scenario_seed=args.scenario_seed, scenarios=args.scenarios,
                  reference_successes=ref_successes, horizon=HORIZON, probes=probes,
                  deltas=interventions, intervention_steps=args.intervention_steps, criterion=args.criterion,
                  environment_steps=steps, candidate_states=len(rows),
                  pairs=len(pairs), scenes_per_matched_arm=unique_scenes, passes_support=source_matches,
                  pair_indices=selections.tolist(), dataset_sha256=digest, trials=rows,
                  fingerprint_scheme=FINGERPRINT_SCHEME, snapshot=bool(capture), avoided_prefix_steps=avoided_prefix_steps,
                  reset_protocol=reset_protocol(args.task_list[args.task_index]))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: result[name] for name in ("reference_successes", "candidate_states", "pairs",
                                                       "scenes_per_matched_arm", "passes_support")}, indent=2))


if __name__ == "__main__":
    main()
