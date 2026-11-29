"""Reconstruct all preexisting CW anchor observations without new perturbation branches."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from cw_feedback import feedback_wrapper
from cw_witness import FINGERPRINT_SCHEME, fingerprint, load_policy, reset


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")

    encoded = args.labels.read_bytes()
    labels = json.loads(encoded)
    if labels.get("fingerprint_scheme") != FINGERPRINT_SCHEME:
        raise ValueError("These labels must be verified under a cross-process simulator fingerprint")
    rows = labels["trials"]
    tasks = ["hammer-v1", "push-wall-v1"]
    env = feedback_wrapper(envs.get_single_env(tasks[0], 0, len(tasks)), envs.MW_OBS_LEN)
    act, moments, source = load_policy(args.run, env, tasks, args.checkpoint)
    if source != labels["source"]:
        raise ValueError("The supplied policy differs from the labeled source")
    sampler = np.random.default_rng(labels["scenario_seed"])
    scene_seeds = sampler.choice(2 ** 31, labels["scenarios"], replace=False)
    by_scene = defaultdict(dict)
    for index, row in enumerate(rows):
        by_scene[row["scene_seed"]][row["step"]] = index
    states = [None] * len(rows)
    steps = 0
    try:
        for scene in scene_seeds:
            noise = sampler.standard_normal((labels["horizon"], env.action_space.shape[0]), dtype=np.float32)
            if scene not in by_scene:
                continue
            observed = by_scene[scene]
            obs = reset(env, scene)
            for step, draw in enumerate(noise):
                if step in observed:
                    index = observed[step]
                    if fingerprint(env, obs) != rows[index]["state_sha256"]:
                        raise ValueError(f"A reconstructed state differs at scene {scene}, step {step}")
                    states[index] = (obs.copy(), *[value.numpy() for value in moments(obs)])
                action = act(obs, draw).numpy()
                obs, _, done, info = env.step(action)
                steps += 1
                if info["success"]:
                    if any(rows[index]["reference_first"] != step + 1 for index in observed.values()):
                        raise ValueError(f"The reconstructed first completion differed at scene {scene}")
                    break
                if done:
                    raise ValueError("Early environment termination during reference replay")
            else:
                raise ValueError(f"No success in a formerly successful scene {scene}")
    finally:
        env.close()
    if any(row is None for row in states):
        raise ValueError("Some observations were unavailable in the reference replay")
    obs, means, log_stds = (np.stack(feature) for feature in zip(*states))
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, observations=obs, means=means, log_stds=log_stds,
                            label_sha256=hashlib.sha256(encoded).hexdigest(), environment_steps=steps)
    print(f"Verified {len(states)} existing states with {steps} environment steps.", flush=True)


if __name__ == "__main__":
    main()
