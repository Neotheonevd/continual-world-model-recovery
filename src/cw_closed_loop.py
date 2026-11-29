"""Score completed Continual World actors on the same independent environment draws."""

import argparse
import json
from pathlib import Path

import numpy as np

from cw_feedback import feedback_wrapper
from cw_witness import FINGERPRINT_SCHEME, load_policy, reset_protocol, rollout


def summarize(episodes, comparisons, horizon, sampler):
    sampled = sampler.integers(len(episodes), size=(2000, len(episodes)))
    acts = {arm: np.asarray([row["first_success"][arm] or horizon + 1 for row in episodes], dtype=np.int32)
            for arm in episodes[0]["first_success"]}
    report = {}
    for deadline in (100, horizon):
        times = {arm: np.minimum(values, deadline + 1) for arm, values in acts.items()}
        wins = {arm: values <= deadline for arm, values in times.items()}
        arms = {arm: dict(successes=int(wins[arm].sum()), capped_mean_time=float(values.mean()))
                for arm, values in times.items()}
        paired = {}
        for left, right in comparisons:
            success_difference = wins[left].astype(np.int32) - wins[right]
            time_saved = times[right] - times[left]
            paired[f"{left}_vs_{right}"] = dict(
                success_difference=float(success_difference.mean()),
                success_difference_95=np.quantile(success_difference[sampled].mean(axis=1), (.025, .975)).tolist(),
                left_only=int(np.count_nonzero(success_difference > 0)), right_only=int(np.count_nonzero(success_difference < 0)),
                mean_time_saved=float(time_saved.mean()),
                mean_time_saved_95=np.quantile(time_saved[sampled].mean(axis=1), (.025, .975)).tolist(),
            )
        report[str(deadline)] = dict(arms=arms, paired=paired)
    return report


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs=2, default=["hammer-v1", "push-wall-v1"])
    parser.add_argument("--run", action="append", metavar="NAME=RUN", required=True)
    parser.add_argument("--compare", action="append", metavar="LEFT=RIGHT", required=True)
    parser.add_argument("--scenario-seed", type=int, required=True)
    parser.add_argument("--scenarios", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.scenarios < 1 or args.out.exists():
        parser.error("choose a positive scene count and a new output file")
    paths = {}
    for option in args.run:
        arm, dirname = option.split("=", 1)
        run = Path(dirname)
        if arm in paths or not (run / "status.txt").is_file():
            parser.error("require distinct arms with completed training")
        paths[arm] = run
    comparisons = [tuple(value.split("=", 1)) for value in args.compare]
    if any(len(pair) != 2 or pair[0] == pair[1] or any(arm not in paths for arm in pair) for pair in comparisons):
        parser.error("compare two distinct measured arms")
    horizon = envs.META_WORLD_TIME_HORIZON
    if horizon <= 100:
        raise ValueError("The audit expects a separate early and official deadline")

    records = {}
    for index, task in enumerate(args.tasks):
        env = feedback_wrapper(envs.get_single_env(task, index, len(args.tasks)), envs.MW_OBS_LEN)
        actors, sources, episodes = {}, {}, []
        sampler = np.random.default_rng(np.random.SeedSequence([args.scenario_seed, index]))
        scenes = sampler.choice(2 ** 31, args.scenarios, replace=False)
        try:
            for arm, run in paths.items():
                actors[arm], _, sources[arm] = load_policy(run, env, args.tasks)
            for scene in scenes:
                noise = sampler.standard_normal((horizon, env.action_space.shape[0]), dtype=np.float32)
                outcomes, reset_digests = {}, set()
                for arm, policy in actors.items():
                    _, state, outcomes[arm] = rollout(env, policy, scene, noise, horizon, ())
                    reset_digests.add(state[0])
                if len(reset_digests) != 1:
                    raise ValueError(f"Scenarios differ across policies in {task} at scene {scene}")
                episodes.append(dict(scene_seed=int(scene), reset_sha256=reset_digests.pop(), first_success=outcomes))
        finally:
            env.close()
        records[task] = dict(actors=sources, episodes=episodes, summary=summarize(episodes, comparisons, horizon, sampler),
                             environment_steps=args.scenarios * len(paths) * horizon, reset_protocol=reset_protocol(task))
        print(task, json.dumps(records[task]["summary"]), flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(scenario_seed=args.scenario_seed, horizon=horizon, scenarios_per_task=args.scenarios,
                       results=records, fingerprint_scheme=FINGERPRINT_SCHEME), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
