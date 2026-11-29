"""Test whether coordinate interventions predict the effect of unseen joint action shifts."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from cw_anchor_data import HORIZON, PERTURBATION, PROBE_STEPS, intervene, run_perturbation
from cw_feedback import feedback_wrapper
from cw_witness import load_policy, rollout


def capped(value):
    return HORIZON + 1 if value is None else value


def compare(record):
    outcomes = []
    for row in record["states"]:
        for trial in row["joint"]:
            minus, plus = (capped(value) for value in trial["completed_at"])
            score = trial["plus_minus_prediction"]
            # Against the expected time from choosing each direction with probability one half.
            gain = float(np.sign(score)) * (plus - minus) / 2
            outcomes.append((gain, int(gain > 0), int(gain != 0), int(plus == minus), int(score == 0)))
    return np.asarray(outcomes, dtype=np.float64).reshape(-1, 5).sum(axis=0), len(outcomes)


def summarize(records):
    scene_totals, counts = zip(*(compare(scene) for scene in records))
    totals, counts = np.asarray(scene_totals), np.asarray(counts)
    gain, correct, comparable, actual_ties, predicted_ties = totals.sum(axis=0)
    explored = int(counts.sum())
    supported_scenes = int(np.count_nonzero(totals[:, 2]))
    rng = np.random.default_rng(20261216)
    samples = rng.integers(len(records), size=(2000, len(records)))
    sampled_counts = counts[samples].sum(axis=1)
    nonempty = sampled_counts > 0
    sample_gains = np.sum(totals[samples, 0], axis=1)[nonempty] / sampled_counts[nonempty]
    confidence = np.quantile(sample_gains, (.025, .975)).tolist() if sample_gains.size else None
    accuracy = correct / comparable if comparable else None
    return dict(pairs=explored, actual_ties=int(actual_ties), predicted_ties=int(predicted_ties),
                comparable=int(comparable), supported_scenes=supported_scenes, accuracy=accuracy,
                mean_steps_saved=gain / explored if explored else None, steps_saved_95=confidence,
                passes_development_gate=bool(supported_scenes >= 32 and accuracy > .55 and confidence[0] > 0))


def measure(env, actor, scene, noise, pool, sampler):
    actions, states, first = rollout(env, actor, scene, noise, HORIZON, PROBE_STEPS)
    record = dict(scene_seed=int(scene), reference_completed_at=first, states=[])
    interactions = HORIZON
    if first is None:
        return record, interactions
    low, high = env.action_space.low, env.action_space.high
    for step in PROBE_STEPS:
        if step >= first:
            break
        coordinate = []
        for index in range(noise.shape[1]):
            outcomes = [intervene(env, actor, noise, scene, actions, states, step, index, offset, 5)
                        for offset in (-PERTURBATION, PERTURBATION)]
            coordinate.append(outcomes)
        gradient = np.asarray([(capped(plus) - capped(minus)) / (2 * PERTURBATION) for minus, plus in coordinate])
        joint = []
        for direction in pool[sampler.choice(len(pool), 4, replace=False)]:
            outcomes = []
            for sign in (-1, 1):
                offset = sign * direction

                def shift(command):
                    np.clip(command + offset, low, high, out=command)

                outcomes.append(run_perturbation(env, actor, noise, scene, actions, states, step, shift, 5))
            score = float(2 * np.dot(gradient, direction))
            joint.append(dict(direction=direction.tolist(), completed_at=outcomes,
                              plus_minus_prediction=0.0 if abs(score) <= 1e-10 else score))
        interactions += sum(HORIZON if time is None else time for pair in coordinate for time in pair)
        interactions += sum(HORIZON if time is None else time for pair in joint for time in pair["completed_at"])
        record["states"].append(dict(step=step, state_sha256=states[step], coordinate=coordinate, joint=joint))
    return record, interactions


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scenario-seed", type=int, required=True)
    parser.add_argument("--scenarios", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.scenarios <= 0 or args.out.exists():
        parser.error("choose a positive scene count and a new output file")
    tasks = ["hammer-v1", "push-wall-v1"]
    env = feedback_wrapper(envs.get_single_env(tasks[0], 0, 2), envs.MW_OBS_LEN)
    actor, _, source = load_policy(args.reference, env, tasks)
    generator = np.random.default_rng(args.scenario_seed)
    direction_generator = np.random.default_rng(args.scenario_seed + 501)
    seeds = generator.choice(2 ** 31, args.scenarios, replace=False)
    width = env.action_space.shape[0]
    pool = .25 * np.asarray([(1, *signs) for signs in product((-1, 1), repeat=width - 1)], dtype=np.float32)
    results, steps = [], 0
    try:
        for scene in seeds:
            noise = generator.standard_normal((HORIZON, width), dtype=np.float32)
            result, interactions = measure(env, actor, scene, noise, pool, direction_generator)
            results.append(result)
            steps += interactions
    finally:
        env.close()
    summary = summarize(results)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(source=source, task=tasks[0], scenario_seed=args.scenario_seed, horizon=HORIZON,
                       intervention_steps=5, environment_steps=steps, summary=summary, results=results),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
