"""Replay one additional policy block to separate Gaussian mean and noise drift."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from cw_feedback import feedback_wrapper
from cw_policy_block_audit import HORIZON, NODES, PROBE_STEPS, TASKS, WEIGHTS, finish
from cw_snapshot import Snapshot
from cw_witness import FINGERPRINT_SCHEME, load_policy, replay_prefix, rollout


def moments(parameters, high):
    mu, log_std = (np.asarray(v) for v in parameters)
    actions = np.tanh(mu + np.sqrt(2) * NODES[:, None] * np.exp(log_std)) * high
    weights = WEIGHTS / np.sqrt(np.pi)
    mean = weights @ actions
    return mean, weights @ np.square(actions - mean)


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--updated", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.audit.read_bytes()
    audit = json.loads(raw)
    if (args.out.exists() or audit["task"] != TASKS[0] or audit["horizon"] != HORIZON
            or audit["fingerprint_scheme"] != FINGERPRINT_SCHEME):
        parser.error("choose a matching audit and an unused output")
    env = feedback_wrapper(envs.get_single_env(TASKS[0], 0, len(TASKS)), envs.MW_OBS_LEN)
    old, old_moments, old_source = load_policy(args.reference, env, TASKS, args.checkpoint)
    new, new_moments, new_source = load_policy(args.updated, env, TASKS)
    if old_source != audit["reference"] or new_source != audit["updated"]:
        raise ValueError("Both Actor checkpoints must match the measured block audit")

    @tf.function(input_signature=[tf.TensorSpec([env.observation_space.shape[0]], tf.float32),
                                  tf.TensorSpec(env.action_space.shape, tf.float32)])
    def mixed(obs, noise):
        mu, _ = new_moments(obs)
        _, log_std = old_moments(obs)
        return tf.tanh(mu + tf.exp(log_std) * noise) * env.action_space.high[0]

    rng = np.random.default_rng(audit["scenario_seed"])
    scenes = rng.choice(2**31, len(audit["scenes"]), replace=False)
    if scenes.tolist() != audit["scenes"]:
        raise ValueError("The declared random stream no longer reproduces the audit")
    labels = {(row["scene_seed"], row["step"]): row for row in audit["records"]}
    records, simulator_steps = [], 0
    shape = (HORIZON, env.action_space.shape[0])
    try:
        for index, scene in enumerate(scenes, 1):
            noise = rng.standard_normal((4, *shape), dtype=np.float32)
            actions, states, _ = rollout(env, new, scene, noise[0], HORIZON, PROBE_STEPS)
            simulator_steps += HORIZON
            for step in PROBE_STEPS:
                key = (int(scene), step)
                if key not in labels:
                    continue
                label = labels[key]
                if states[step] != label["state_sha256"]:
                    raise ValueError(f"Audit replay diverged at scene {scene}, step {step}")
                obs = replay_prefix(env, scene, actions, states, step)
                simulator_steps += step
                point = Snapshot.capture(env, obs)
                u0, var0 = moments(old_moments(obs), env.action_space.high)
                u1, var1 = moments(new_moments(obs), env.action_space.high)
                if not np.allclose(u1 - u0, label["action_delta"], rtol=0, atol=1e-9):
                    raise ValueError("The actor means differ from the original audit")
                outcomes = []
                for draws in noise[2:]:
                    first, used = finish(env, point, mixed, old, draws, step)
                    outcomes.append(first)
                    simulator_steps += used
                records.append(dict(scene_seed=int(scene), step=step, mixed_first_success=outcomes,
                                    action_variance_delta=(var1 - var0).tolist()))
            if index % 24 == 0:
                print(f"Replayed {index}/{len(scenes)} and used {simulator_steps} steps.", flush=True)
    finally:
        env.close()
    if len(records) != len(labels):
        raise ValueError("Did not recreate every audited state")
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(audit_sha256=hashlib.sha256(raw).hexdigest(), task=audit["task"], records=records,
                       simulator_steps=simulator_steps), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
