"""Audit how a learned update changes individual closed-loop decisions in CW."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from cw_feedback import feedback_wrapper
from cw_metrics import unique_log
from cw_witness import FINGERPRINT_SCHEME, load_policy, replay_prefix, rollout


def load_critic_pair(run, env, tasks, checkpoint=None):
    from continualworld import envs
    from continualworld.sac import models
    from continualworld.utils.utils import get_activation_from_str

    config = json.loads(unique_log(run, "config.json").read_text(encoding="utf-8"))
    if config.get("feedback_arm") is None or config.get("use_popart", False):
        raise ValueError("This diagnostic uses the regular twin critic from feedback SAC")
    models.MW_OBS_LEN = envs.MW_OBS_LEN + envs.MW_ACT_LEN + 3
    width, action_width = env.observation_space.shape[0], env.action_space.shape[0]
    critic_options = dict(input_dim=width + action_width, hidden_sizes=config["hidden_sizes"],
                          activation=get_activation_from_str(config["activation"]),
                          use_layer_norm=config["use_layer_norm"], num_heads=len(tasks),
                          hide_task_id=config["hide_task_id"])
    critics = {name: models.MlpCritic(**critic_options) for name in ("critic1", "critic2")}
    for name, critic in critics.items():
        critic(tf.zeros((1, width), dtype=tf.float32), tf.zeros((1, action_width), dtype=tf.float32))
        if checkpoint is None:
            critic.load_weights(str(run / "checkpoints" / name)).assert_consumed()
    if checkpoint is not None:
        tf.train.Checkpoint(**critics).read(str(checkpoint / "weights")).expect_partial().assert_existing_objects_matched()

    @tf.function(input_signature=(tf.TensorSpec((width,), tf.float32), tf.TensorSpec((2, action_width), tf.float32)))
    def values(observation, commands):
        states = tf.stack((observation, observation))
        return tf.stack([critic(states, commands) for critic in critics.values()])

    return values


def execute(env, first, reference, scene, noise, actions, states, step, block, horizon, full_budget):
    obs = replay_prefix(env, scene, actions, states, step)
    first_command, first_success = None, None
    for time in range(step + 1, horizon + 1):
        policy = first if time <= step + block else reference
        command = policy(obs, noise[time - 1]).numpy()
        if first_command is None:
            first_command = command
        obs, _, done, info = env.step(command)
        if first_success is None and info["success"]:
            first_success = time
            if not full_budget:
                break
        if done:
            if full_budget and time != horizon:
                raise ValueError("Equal-budget branch ended early")
            break
    return first_success, time, first_command


def audit(env, starting, challenger, scene, noise, horizon, probe_steps, blocks, reference_noise, branch_noise=None,
          critic_pairs=None):
    reference, reference_moments = starting
    candidate, candidate_moments = challenger
    actions, states, first = rollout(env, candidate, scene, noise, horizon, probe_steps)
    decisions, interactions = {}, horizon
    full_budget = reference_noise is not None
    branch_draws = noise if branch_noise is None else branch_noise
    for step in probe_steps:
        if first is not None and first <= step:
            continue
        obs = replay_prefix(env, scene, actions, states, step)
        interactions += step
        mu_old, log_std_old = [value.numpy() for value in reference_moments(obs)]
        mu_new, log_std_new = [value.numpy() for value in candidate_moments(obs)]
        log_ratio = log_std_new - log_std_old
        kl = log_ratio + .5 * (np.exp(-2 * log_ratio) + ((mu_new - mu_old) * np.exp(-log_std_new)) ** 2 - 1)
        fallback, elapsed, old_command = execute(env, reference, reference, scene, branch_draws, actions, states, step, 1,
                                                 horizon, full_budget)
        interactions += elapsed
        updates = {}
        for block in blocks:
            changed, elapsed, command = execute(env, candidate, reference, scene, branch_draws, actions, states, step,
                                                block, horizon, full_budget)
            if branch_noise is None and not np.array_equal(actions[step], command):
                raise ValueError(f"The candidate decision replay changed at scene {scene}, step {step}")
            interactions += elapsed
            updates[str(block)] = changed
        decisions[str(step)] = dict(reference_first=fallback, replacements=updates, actor_kl=float(kl.sum()),
                                    command_distance=float(np.linalg.norm(command - old_command)),
                                    branch_sha256=states[step])
        if critic_pairs is not None:
            actions_to_score = np.stack((old_command, command))
            decisions[str(step)]["critic_values"] = [pair(obs, actions_to_score).numpy().tolist()
                                                      for pair in critic_pairs]
        if full_budget:
            alternatives = []
            for draws in reference_noise:
                alternative, elapsed, _ = execute(env, reference, reference, scene, draws, actions, states, step, 1,
                                                   horizon, True)
                interactions += elapsed
                alternatives.append(alternative)
            decisions[str(step)]["reference_repetitions"] = alternatives
    return dict(scene_seed=int(scene), native_candidate_first=first, decisions=decisions), interactions


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--task-list", nargs=2, default=("hammer-v1", "push-wall-v1"))
    parser.add_argument("--scenario-seed", type=int, required=True)
    parser.add_argument("--scenarios", type=int, required=True)
    parser.add_argument("--equal-budget-reference", action="store_true")
    parser.add_argument("--independent-branch-noise", action="store_true",
                        help="isolate diagnostic sampling from the native outcome sampling")
    parser.add_argument("--critic-baseline", action="store_true", help="record both trained critics' two action scores")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.scenarios <= 0 or args.out.exists():
        parser.error("choose a positive scene count and a new output file")
    tasks = list(args.task_list)
    env = feedback_wrapper(envs.get_single_env(tasks[0], 0, 2), envs.MW_OBS_LEN)
    reference, old_moments, old_config = load_policy(args.reference, env, tasks, args.reference_checkpoint)
    candidate, new_moments, new_config = load_policy(args.candidate, env, tasks)
    critic_pairs = (load_critic_pair(args.reference, env, tasks, args.reference_checkpoint),
                    load_critic_pair(args.candidate, env, tasks)) if args.critic_baseline else None
    generator = np.random.default_rng(args.scenario_seed)
    baseline_generator = np.random.default_rng(args.scenario_seed + 1979)
    branch_generator = np.random.default_rng(args.scenario_seed + 3989)
    seeds = generator.choice(2 ** 31, args.scenarios, replace=False)
    horizon = envs.META_WORLD_TIME_HORIZON
    probe_steps, blocks = (25, 50, 100), (1, 5)
    results, total = [], 0
    try:
        for index, scene in enumerate(seeds, 1):
            noise = generator.standard_normal((horizon, env.action_space.shape[0]), dtype=np.float32)
            repeats = None
            if args.equal_budget_reference:
                repeats = baseline_generator.standard_normal((len(blocks), *noise.shape), dtype=np.float32)
            diagnostics = (branch_generator.standard_normal(noise.shape, dtype=np.float32)
                           if args.independent_branch_noise else None)
            row, count = audit(env, (reference, old_moments), (candidate, new_moments), scene, noise,
                               horizon, probe_steps, blocks, repeats, diagnostics, critic_pairs)
            results.append(row)
            total += count
            if index % 32 == 0:
                print(f"Audited {index}/{len(seeds)} scenarios with {total} environment steps so far.", flush=True)
    finally:
        env.close()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(reference=old_config, candidate=new_config, task=tasks[0], scenario_seed=args.scenario_seed,
                       horizon=horizon, probe_steps=probe_steps, blocks=blocks, environment_steps=total, results=results,
                       equal_budget_reference=args.equal_budget_reference,
                       independent_branch_noise=args.independent_branch_noise, critic_baseline=args.critic_baseline,
                       fingerprint_scheme=FINGERPRINT_SCHEME),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Audited {len(results)} scenarios with {total} environment steps.", flush=True)


if __name__ == "__main__":
    main()
