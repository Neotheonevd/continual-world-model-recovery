"""Evaluate matched, replay-verified recovery interventions in Continual World."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from cw_accelerated import configure
from cw_feedback import feedback_wrapper
from cw_metrics import unique_log


PHYSICS_FIELDS = ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "qacc_warmstart")
FINGERPRINT_SCHEME = "cw_physics_v2"


def fingerprint(env, obs):
    sim = env.unwrapped.sim
    digest = hashlib.sha256(FINGERPRINT_SCHEME.encode("ascii"))

    def update(value):
        if value is None:
            digest.update(b"absent\0")
            return
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            raise TypeError("A simulator fingerprint field is not numeric")
        digest.update(f"{array.dtype.str}:{array.shape}\0".encode("ascii"))
        digest.update(array.tobytes())

    update(obs)
    for field in PHYSICS_FIELDS:
        update(getattr(sim.data, field))
    return digest.hexdigest()


def reset(env, seed):
    if getattr(env, "name", None) == "faucet-close-v1":
        # The pinned simulator warms up the robot with the preceding scene's faucet pose.
        # Restore the model defaults before a counterfactual reset of a saved scene.
        model = env.unwrapped.sim.model
        if not hasattr(env, "_initial_faucet_positions"):
            ids = [model.body_name2id(name) for name in ("faucet", "faucetBase")]
            env._initial_faucet_positions = ids, model.body_pos[ids].copy()
        ids, positions = env._initial_faucet_positions
        model.body_pos[ids] = positions
    np.random.seed(int(seed))
    random.seed(int(seed))
    return env.reset()


def reset_protocol(task):
    return "restore_original_faucet_pose" if task == "faucet-close-v1" else "seeded_upstream_reset"


def load_policy(run, env, task_names, checkpoint=None, interpolation=None):
    from continualworld import envs
    from continualworld.sac import models
    from continualworld.utils.utils import get_activation_from_str

    config = json.loads(unique_log(run, "config.json").read_text(encoding="utf-8"))
    if config["task_list"] != task_names or not config["multihead_archs"]:
        raise ValueError(f"Unexpected task sequence or actor architecture: {run}")
    with_feedback = config.get("feedback_arm") is not None
    shared_width = envs.MW_OBS_LEN + (envs.MW_ACT_LEN + 3 if with_feedback else 0)
    models.MW_OBS_LEN = shared_width
    observation_width = shared_width + len(task_names)
    actor = configure(config["seed"], False)(
        input_dim=observation_width, action_space=env.action_space,
        hidden_sizes=config["hidden_sizes"], activation=get_activation_from_str(config["activation"]),
        use_layer_norm=config["use_layer_norm"], num_heads=len(task_names), hide_task_id=config["hide_task_id"],
    )
    actor(tf.zeros((1, observation_width), dtype=tf.float32))
    if checkpoint is None:
        weight_prefix = run / "checkpoints" / "actor"
        actor.load_weights(str(weight_prefix)).assert_consumed()
    else:
        weight_prefix = checkpoint / "weights"
        tf.train.Checkpoint(actor=actor).read(str(weight_prefix)).expect_partial().assert_existing_objects_matched()

    blend = {}
    if interpolation is not None:
        other, fraction = interpolation
        if checkpoint is not None or not 0 < fraction < 1:
            raise ValueError("Interpolate final actors at a strictly interior fraction")
        other_config = json.loads(unique_log(other, "config.json").read_bytes())
        keys = ("seed", "task_list", "hidden_sizes", "activation", "use_layer_norm", "multihead_archs", "hide_task_id")
        if (not with_feedback or not other_config.get("feedback_arm")
                or any(config[key] != other_config[key] for key in keys)):
            raise ValueError("The two feedback Actors must have the same architecture, seed, and task sequence")
        original = actor.get_weights()
        actor.load_weights(str(other / "checkpoints" / "actor")).assert_consumed()
        alternate = actor.get_weights()
        values = [(1 - fraction) * left + fraction * right for left, right in zip(original, alternate)]
        actor.set_weights(values)
        blend = dict(interpolated_with=other.name, interpolation_fraction=fraction)

    @tf.function(input_signature=[tf.TensorSpec([env.observation_space.shape[0]], tf.float32)])
    def moments(observation):
        obs = observation[None]
        if not with_feedback:
            obs = tf.concat((obs[:, :envs.MW_OBS_LEN], obs[:, -len(task_names):]), axis=1)
        x = actor.core(obs[:, :shared_width] if actor.hide_task_id else obs)
        mu = models._choose_head(actor.head_mu(x), obs, actor.num_heads)
        log_std = models._choose_head(actor.head_log_std(x), obs, actor.num_heads)
        log_std = tf.clip_by_value(log_std, models.LOG_STD_MIN, models.LOG_STD_MAX)
        return mu[0], log_std[0]

    @tf.function(input_signature=[tf.TensorSpec([env.observation_space.shape[0]], tf.float32),
                                  tf.TensorSpec([env.action_space.shape[0]], tf.float32)])
    def act(observation, noise):
        mu, log_std = moments(observation)
        return tf.tanh(mu + tf.exp(log_std) * noise) * actor.action_space.high[0]

    digest = hashlib.sha256()
    for weight in actor.weights:
        digest.update(np.ascontiguousarray(weight.numpy()).tobytes())
    return act, moments, dict(run=run.name, checkpoint=str(weight_prefix.relative_to(run)), sha256=digest.hexdigest(),
                              training_seed=config["seed"], feedback=with_feedback, **blend)


def rollout(env, act, scene, noise, horizon, watched):
    obs = reset(env, scene)
    actions, fingerprints, first = [], {0: fingerprint(env, obs)}, None
    for step in range(1, horizon + 1):
        action = act(obs, noise[step - 1]).numpy()
        actions.append(action)
        obs, _, done, info = env.step(action)
        if first is None and info["success"]:
            first = step
        if step in watched:
            fingerprints[step] = fingerprint(env, obs)
        if done:
            if step != horizon:
                raise ValueError("The trial ended before the requested horizon")
            break
    return actions, fingerprints, first


def replay_prefix(env, scene, actions, fingerprints, step):
    obs = reset(env, scene)
    if fingerprint(env, obs) != fingerprints[0]:
        raise ValueError(f"Scenario reset changed: {scene}")
    for time, action in enumerate(actions[:step], 1):
        obs, _, done, _ = env.step(action)
        if done or (time in fingerprints and fingerprint(env, obs) != fingerprints[time]):
            raise ValueError(f"Prefix replay diverged at scene {scene}, step {time}")
    return obs


def takeover(env, reference, scene, noise, actions, fingerprints, step, horizon):
    obs = replay_prefix(env, scene, actions, fingerprints, step)
    for time in range(step + 1, horizon + 1):
        action = reference(obs, noise[time - 1]).numpy()
        obs, _, done, info = env.step(action)
        if info["success"]:
            return time, time
        if done:
            break
    return None, time


def by_deadline(first, deadline):
    return first is not None and first <= deadline


def summarize(records, deadlines, takeovers, all_branches):
    result = {}
    for deadline in deadlines:
        eligible = [row for row in records if by_deadline(row["reference_first"], deadline)]
        failures = [row for row in eligible if not by_deadline(row["candidate_first"], deadline)]
        result[str(deadline)] = {
            "reference_successes": len(eligible),
            "candidate_successes": sum(by_deadline(row["candidate_first"], deadline) for row in records),
            "reference_success_candidate_failure": len(failures),
            "takeover_successes": {str(step): sum(by_deadline(row["takeover_first"][str(step)], deadline)
                                                  for row in failures)
                                   for step in takeovers if step < deadline},
        }
        if all_branches:
            result[str(deadline)]["hybrid_successes"] = {
                str(step): sum(by_deadline(row["takeover_first"][str(step)], deadline) for row in records)
                for step in takeovers if step < deadline
            }
    return result


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path)
    parser.add_argument("--candidate", metavar="NAME=RUN", action="append", required=True)
    parser.add_argument("--task-list", nargs="+", required=True)
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--scenario-seed", type=int, required=True)
    parser.add_argument("--scenarios", type=int, required=True)
    parser.add_argument("--all-branches", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.task_index < len(args.task_list) or args.scenarios <= 0 or args.out.exists():
        parser.error("choose a valid task, a positive scenario count, and a new output file")

    deadlines = (100, envs.META_WORLD_TIME_HORIZON)
    horizon = max(deadlines)
    takeovers = (25, 50, 100, 150, 175)
    task_name = args.task_list[args.task_index]
    env = feedback_wrapper(envs.get_single_env(task_name, args.task_index, len(args.task_list)), envs.MW_OBS_LEN)
    reference, _, source = load_policy(args.reference, env, args.task_list, args.reference_checkpoint)
    policies, models = {}, {}
    for spec in args.candidate:
        name, path = spec.split("=", 1)
        if not name or name in policies:
            parser.error("candidate names must be nonempty and distinct")
        policies[name], _, models[name] = load_policy(Path(path), env, args.task_list)

    sampler = np.random.default_rng(args.scenario_seed)
    scenes = sampler.choice(2 ** 31, args.scenarios, replace=False)
    records = {name: [] for name in policies}
    steps = dict(reference=0, candidates={name: 0 for name in policies}, replay_and_takeover=0)
    for scene in scenes:
        noise = sampler.standard_normal((horizon, env.action_space.shape[0]), dtype=np.float32)
        _, reference_states, ref_first = rollout(env, reference, scene, noise, horizon, ())
        steps["reference"] += horizon
        for name, policy in policies.items():
            actions, states, own_first = rollout(env, policy, scene, noise, horizon, takeovers)
            steps["candidates"][name] += horizon
            if states[0] != reference_states[0]:
                raise ValueError(f"Policies did not start from the same simulator state: {scene}")
            probes = {}
            for step in takeovers:
                relevant = any(step < deadline and by_deadline(ref_first, deadline)
                               and not by_deadline(own_first, deadline) for deadline in deadlines)
                if args.all_branches or relevant:
                    if by_deadline(own_first, step):
                        probes[str(step)] = own_first
                        continue
                    first, interactions = takeover(env, reference, scene, noise, actions, states, step, horizon)
                    probes[str(step)] = first
                    steps["replay_and_takeover"] += interactions
            records[name].append(dict(scene_seed=int(scene), initial_sha256=states[0], reference_first=ref_first,
                                      candidate_first=own_first, takeover_first=probes))
    env.close()
    result = dict(task=task_name, task_index=args.task_index, scenario_seed=args.scenario_seed,
                  scenarios=args.scenarios, deadlines=deadlines, takeovers=takeovers, reference=source,
                  candidates=models, environment_steps=steps, all_branches=args.all_branches,
                  summary={name: summarize(rows, deadlines, takeovers, args.all_branches)
                           for name, rows in records.items()},
                  trials=records, upstream=Path(os.environ["CW_UPSTREAM"]).name, fingerprint_scheme=FINGERPRINT_SCHEME,
                  reset_protocol=reset_protocol(task_name))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
