"""Select and evaluate paired Actor interpolations on disjoint native scenarios."""

import argparse
import json
from pathlib import Path

import numpy as np

from cw_closed_loop import summarize
from cw_feedback import feedback_wrapper
from cw_witness import FINGERPRINT_SCHEME, load_policy, reset_protocol, rollout


GRID = {"frozen": 0.0, "mix25": .25, "mix50": .5, "mix75": .75, "update": 1.0}
TAKEOVER = 50


def hybrid(candidate, reference):
    step = 0

    def act(obs, noise):
        nonlocal step
        policy = candidate if step < TAKEOVER else reference
        step += 1
        return policy(obs, noise)

    return act


def compare_rollouts(env, scene, branches, horizon):
    outcome, digests = {}, set()
    for name, actor, noise in branches:
        _, states, outcome[name] = rollout(env, actor, scene, noise, horizon, ())
        digests.add(states[0])
    if len(digests) != 1:
        raise ValueError(f"Mismatched simulator resets for {env.name} at {scene}")
    return outcome, digests.pop()


def calibrate(env, actors, reference, sampler, count, horizon):
    rows = []
    shape = (horizon, env.action_space.shape[0])
    for scene in sampler.choice(2**31, count, replace=False):
        a, b = sampler.standard_normal((2, *shape), dtype=np.float32)
        trials = [(arm, actor, a) for arm, actor in actors.items()]
        if reference is not None:
            for arm, actor in actors.items():
                trials.extend(((f"{arm}/replicate", actor, b), (f"{arm}/takeover", hybrid(actor, reference), b)))
        outcomes, initial = compare_rollouts(env, scene, trials, horizon)
        rows.append(dict(scene_seed=int(scene), reset_sha256=initial, first_success=outcomes))
    return dict(episodes=rows, environment_steps=len(rows) * len(trials) * horizon,
                reset_protocol=reset_protocol(env.name))


def choose(calibration, tasks, count):
    old, new = (calibration[task]["episodes"] for task in tasks)

    def succeeds(rows, key):
        return sum(row["first_success"][key] is not None for row in rows)

    scores = {}
    for arm, fraction in GRID.items():
        direct = succeeds(old, arm)
        scores[arm] = dict(alpha=fraction, new=succeeds(new, arm),
                           terminal=direct + succeeds(old, f"{arm}/replicate"),
                           takeover=direct + succeeds(old, f"{arm}/takeover"))
    eligible = [arm for arm, score in scores.items() if score["new"] >= scores["update"]["new"] - .05 * count]
    selected = {metric: max(eligible, key=lambda arm: (scores[arm][metric], scores[arm]["new"], GRID[arm]))
                for metric in ("terminal", "takeover")}
    return selected, scores


def checkpoint_origin(run):
    fork = json.loads(run.joinpath("fork.json").read_bytes())
    keys = ("source", "source_generation", "actor_core_sha256", "shared_steps")
    return {key: fork[key] for key in keys}


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--update", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--tasks", nargs=2, required=True)
    parser.add_argument("--calibration-seed", type=int, required=True)
    parser.add_argument("--test-seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    calibration_path = args.out.with_suffix(".calibration.json")
    if args.calibration_seed == args.test_seed or args.out.exists() or calibration_path.exists():
        parser.error("choose independent streams and new outputs")
    common = checkpoint_origin(args.frozen)
    if (common != checkpoint_origin(args.update) or common["source"] != args.reference.name
            or common["source_generation"] != args.checkpoint.name):
        raise ValueError("Interpolation requires actors trained from the same captured prefix")
    horizon = envs.META_WORLD_TIME_HORIZON
    calibration, models, sources = {}, {}, {}
    for index, task in enumerate(args.tasks):
        env = feedback_wrapper(envs.get_single_env(task, index, len(args.tasks)), envs.MW_OBS_LEN)
        models[task], sources[task] = {}, {}
        for arm, fraction in GRID.items():
            path = args.update if arm == "update" else args.frozen
            interpolation = (args.update, fraction) if 0 < fraction < 1 else None
            actor, _, source = load_policy(path, env, args.tasks, interpolation=interpolation)
            models[task][arm], sources[task][arm] = actor, source
        reference = None
        if index == 0:
            reference, _, sources[task]["reference"] = load_policy(args.reference, env, args.tasks, args.checkpoint)
        sampler = np.random.default_rng(np.random.SeedSequence([args.calibration_seed, index]))
        try:
            calibration[task] = calibrate(env, models[task], reference, sampler, 64, horizon)
        finally:
            env.close()
        print(f"Calibrated {task}", flush=True)
    selected, scores = choose(calibration, args.tasks, 64)
    write_json(calibration_path, dict(initial_checkpoint=common, models=sources, seed=args.calibration_seed,
                                      horizon=horizon, takeover=TAKEOVER, scores=scores, selected=selected,
                                      results=calibration, fingerprint_scheme=FINGERPRINT_SCHEME))
    print(json.dumps(dict(scores=scores, selected=selected)), flush=True)

    results = {}
    selections = tuple(dict.fromkeys((selected["terminal"], selected["takeover"], "update", "frozen")))
    compare = [(arm, "replay") for arm in dict.fromkeys(selected.values())]
    if selected["takeover"] != selected["terminal"]:
        compare.append((selected["takeover"], selected["terminal"]))
    compare.extend((arm, "update") for arm in selections if arm != "update")
    for index, task in enumerate(args.tasks):
        env = feedback_wrapper(envs.get_single_env(task, index, len(args.tasks)), envs.MW_OBS_LEN)
        actor, _, sources[task]["replay"] = load_policy(args.replay, env, args.tasks)
        actors = {arm: models[task][arm] for arm in selections}
        actors["replay"] = actor
        sampler = np.random.default_rng(np.random.SeedSequence([args.test_seed, index]))
        try:
            result = calibrate(env, actors, None, sampler, 128, horizon)
        finally:
            env.close()
        calibration_seeds = {row["scene_seed"] for row in calibration[task]["episodes"]}
        if any(trial["scene_seed"] in calibration_seeds for trial in result["episodes"]):
            raise ValueError(f"Calibration/test scenario overlap in {task}")
        result["summary"] = summarize(result["episodes"], compare, horizon, sampler)
        results[task] = result
        print(task, json.dumps(result["summary"]["200"]), flush=True)
    write_json(args.out, dict(scenario_seed=args.test_seed, calibration_seed=args.calibration_seed, horizon=horizon,
                              chosen=selected, models=sources, results=results, fingerprint_scheme=FINGERPRINT_SCHEME))


if __name__ == "__main__":
    main()
