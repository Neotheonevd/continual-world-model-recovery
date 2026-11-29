"""Test policy-block reuse through physically replayed mixture likelihoods."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cw_feedback import feedback_wrapper
from cw_policy_block_audit import BLOCK, HORIZON, PROBE_STEPS, TASKS, finish, mean_action
from cw_snapshot import Snapshot
from cw_witness import load_policy, replay_prefix, rollout


def branch(env, point, actors, moments, origin, noise, step, continuation):
    obs = point.restore(env)
    density = np.zeros(len(moments))
    for time in range(step + 1, HORIZON + 1):
        draw = noise[time - 1]
        if time <= step + BLOCK:
            parameters = np.asarray([[value.numpy() for value in make(obs)] for make in moments], dtype=np.float64)
            mu, logstd = parameters[:, 0], parameters[:, 1]
            latent = mu[origin] + np.exp(logstd[origin]) * draw
            standard = (latent[None] - mu) * np.exp(-logstd)
            density -= (0.5 * np.square(standard) + logstd).sum(axis=1)
            actor = actors[origin]
        else:
            actor = continuation
        obs, _, done, info = env.step(actor(obs, draw).numpy())
        if info["success"] or done:
            return time if info["success"] else None, density.tolist(), time - step
    return None, density.tolist(), HORIZON - step


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--updated", type=Path, required=True)
    parser.add_argument("--mid-checkpoint", type=Path, required=True)
    parser.add_argument("--local-pool", type=Path, nargs=2)
    parser.add_argument("--target-noise-seed", type=int, default=20261264)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    encoded = args.audit.read_bytes()
    audit = json.loads(encoded)
    if audit["task"] != TASKS[0] or audit["horizon"] != HORIZON or audit["block"] != BLOCK:
        raise ValueError("The source audit must measure the same actor blocks")
    env = feedback_wrapper(envs.get_single_env(TASKS[0], 0, len(TASKS)), envs.MW_OBS_LEN)
    old, p0, old_source = load_policy(args.reference, env, TASKS, args.reference_checkpoint)
    new, p1, new_source = load_policy(args.updated, env, TASKS)
    mid, pm, mid_source = load_policy(args.updated, env, TASKS, args.mid_checkpoint)
    if old_source != audit["reference"] or new_source != audit["updated"]:
        raise ValueError("The source actor hashes must match the prior audit")
    local = [load_policy(args.updated, env, TASKS, checkpoint) for checkpoint in args.local_pool or ()]
    if local:
        local_actors, local_moments, local_sources = zip(*local)
    rng = np.random.default_rng(audit["scenario_seed"])
    independent = np.random.default_rng(args.target_noise_seed)
    scenes = rng.choice(2**31, len(audit["scenes"]), replace=False)
    if scenes.tolist() != audit["scenes"]:
        raise ValueError("The declared scenario stream does not reproduce the source")
    indexed = {(row["scene_seed"], row["step"]): row for row in audit["records"]}
    shape = (HORIZON, env.action_space.shape[0])
    total, records = 0, []
    try:
        for index, scene in enumerate(scenes, 1):
            prior = rng.standard_normal((4, *shape), dtype=np.float32)
            fresh = independent.standard_normal((2, *shape), dtype=np.float32)
            cuts, states, _ = rollout(env, new, scene, prior[0], HORIZON, PROBE_STEPS)
            total += HORIZON
            for step in PROBE_STEPS:
                key = (int(scene), step)
                if key not in indexed:
                    continue
                label = indexed[key]
                if states[step] != label["state_sha256"]:
                    raise ValueError(f"Source state differs at {key}")
                obs = replay_prefix(env, scene, cuts, states, step)
                total += step
                point = Snapshot.capture(env, obs)
                source, adjacent, target = [], [], []
                for trial, draws in enumerate(prior[2:]):
                    for origin in (0, 1):
                        first, logp, used = branch(env, point, (old, new), (p0, p1, pm), origin, draws, step, old)
                        total += used
                        if first != label["paired_first_success"][trial][origin]:
                            raise ValueError(f"Source outcome differs at {key}, trial {trial}")
                        source.append(dict(first_success=first, log_density=logp, origin=origin))
                        if local:
                            first, logp, used = branch(env, point, local_actors, (*local_moments, pm), origin,
                                                       draws, step, old)
                            total += used
                            adjacent.append(dict(first_success=first, log_density=logp, origin=origin))
                for draws in fresh:
                    trial = []
                    for actor in (old, mid):
                        first, used = finish(env, point, actor, old, draws, step)
                        trial.append(first)
                        total += used
                    target.append(trial)
                mean_shift = mean_action(pm(obs), env.action_space.high) - mean_action(p0(obs), env.action_space.high)
                row = dict(scene_seed=int(scene), step=step, source=source, target=target,
                           action_delta=mean_shift.tolist(), state_sha256=states[step])
                if local:
                    row["local_pool"] = adjacent
                records.append(row)
            if index % 32 == 0:
                print(f"Replayed {index}/{len(scenes)}, used {total} steps.", flush=True)
    finally:
        env.close()
    if len(records) != len(indexed):
        raise ValueError("A source state was missed")
    experiment = dict(source_sha256=hashlib.sha256(encoded).hexdigest(), reference=old_source, updated=new_source,
                      intermediate=mid_source, records=records, target_noise_seed=args.target_noise_seed,
                      simulator_steps=total)
    if local:
        experiment["local_actor_sources"] = local_sources
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(experiment, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
