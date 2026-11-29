"""Verify that diagnostic resets reconstruct the same faucet scene and trajectory."""

import argparse
import json
from pathlib import Path
import random

import numpy as np

from cw_feedback import feedback_wrapper
from cw_witness import FINGERPRINT_SCHEME, PHYSICS_FIELDS, fingerprint, reset


def upstream_reset(env, seed):
    np.random.seed(int(seed))
    random.seed(int(seed))
    return env.reset()


def state(env, obs):
    data = env.unwrapped.sim.data
    return {"observation": obs.copy(), **{
        name: None if getattr(data, name) is None else getattr(data, name).copy() for name in PHYSICS_FIELDS
    }}


def trajectory(env, reset_to, scene, commands):
    obs = reset_to(env, scene)
    initial = state(env, obs)
    records = []
    for cmd in commands:
        obs, reward, done, info = env.step(cmd)
        records.append((fingerprint(env, obs), float(reward), bool(done), bool(info["success"])))
    return initial, records


def audit(make_env, reset_to, scenes):
    env = make_env()
    rows = []
    sampler = np.random.default_rng(20261244)
    try:
        for scene in scenes:
            commands = sampler.uniform(-1, 1, size=(100, env.action_space.shape[0])).astype(np.float32)
            first, trace = trajectory(env, reset_to, scene, commands)
            trajectory(env, reset_to, (int(scene) + 104729) % 2 ** 31, commands[:25])
            second, replay = trajectory(env, reset_to, scene, commands)
            initial_changes = [name for name in first if not np.array_equal(first[name], second[name])]
            first_change = next((i for i, (left, right) in enumerate(zip(trace, replay), 1) if left != right), None)
            rows.append(dict(scene=int(scene), initial_changes=initial_changes, first_changed_step=first_change))
    finally:
        env.close()
    return rows


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    scenes = np.r_[1726903300, np.random.default_rng(20261243).choice(2 ** 31, 16, replace=False)]

    def make_env():
        return feedback_wrapper(envs.get_single_env("faucet-close-v1", 0, 2), envs.MW_OBS_LEN)

    result = {"fingerprint_scheme": FINGERPRINT_SCHEME, "upstream": audit(make_env, upstream_reset, scenes),
              "canonical": audit(make_env, reset, scenes)}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print({name: sum(bool(row["initial_changes"] or row["first_changed_step"]) for row in result[name])
           for name in ("upstream", "canonical")}, flush=True)


if __name__ == "__main__":
    main()
