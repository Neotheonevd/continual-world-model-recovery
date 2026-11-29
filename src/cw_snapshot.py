"""Audit same-scene MuJoCo snapshot restoration against full replay in two CW tasks."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import numpy as np

from cw_feedback import feedback_wrapper
from cw_witness import FINGERPRINT_SCHEME, PHYSICS_FIELDS, fingerprint, load_policy, replay_prefix, rollout


TASKS = ("hammer-v1", "push-wall-v1")
PROBE_STEPS = (25, 50, 100)
SIM_INPUTS = (*PHYSICS_FIELDS, "qfrc_applied", "xfrc_applied", "userdata")


@dataclass
class Snapshot:
    joint_and_mocap: tuple
    physics_inputs: dict
    sites: np.ndarray
    target: np.ndarray
    path_length: int
    picked: bool
    elapsed: int
    has_succeeded: bool
    observation: np.ndarray
    previous_hand: np.ndarray
    numpy_random: tuple
    python_random: tuple

    @classmethod
    def capture(cls, env, obs):
        base = env.unwrapped
        inputs = {name: value.copy() for name in SIM_INPUTS if (value := getattr(base.data, name)) is not None}
        return cls(base.get_env_state(), inputs,
                   base.model.site_pos.copy(), base._target_pos.copy(), base.curr_path_length, base.pickCompleted,
                   env.env.env._elapsed_steps, env.env.current_success, obs.copy(), env.previous_hand.copy(),
                   np.random.get_state(), random.getstate())

    def restore(self, env):
        base = env.unwrapped
        if not np.array_equal(base._target_pos, self.target):
            raise ValueError("Snapshots must be restored in the same randomized scene")
        np.copyto(base.model.site_pos, self.sites)
        for name, value in self.physics_inputs.items():
            np.copyto(getattr(base.data, name), value)
        base.set_env_state(self.joint_and_mocap)
        # The forward call may normalize quaternion inputs and change the solver's warm start.
        for name, value in self.physics_inputs.items():
            np.copyto(getattr(base.data, name), value)
        base.curr_path_length = self.path_length
        base.pickCompleted = self.picked
        env.env.env._elapsed_steps = self.elapsed
        env.env.current_success = self.has_succeeded
        env.previous_hand = self.previous_hand.copy()
        np.random.set_state(self.numpy_random)
        random.setstate(self.python_random)
        return self.observation.copy()


def suffix(env, act, obs, noise, step):
    trace = []
    for draw in noise[step:]:
        action = act(obs, draw).numpy()
        obs, reward, done, info = env.step(action)
        trace.append((fingerprint(env, obs), action.tobytes(), float(reward), bool(info["success"]), done))
    return trace


def compare(env, act, scene, generator, horizon, branches):
    noise = generator.standard_normal((horizon, env.action_space.shape[0]), dtype=np.float32)
    actions, states, _ = rollout(env, act, scene, noise, horizon, PROBE_STEPS)
    disagreements, steps_saved = [], 0
    timings = dict(replay=0.0, snapshot=0.0)
    for step in PROBE_STEPS:
        started = time.perf_counter()
        obs = replay_prefix(env, scene, actions, states, step)
        point = Snapshot.capture(env, obs)
        capture_time = time.perf_counter() - started
        timings["snapshot"] += capture_time
        for branch in range(branches):
            draws = generator.standard_normal(noise.shape, dtype=np.float32)
            previous_successes = len(env.env.successes)
            started = time.perf_counter()
            obs = replay_prefix(env, scene, actions, states, step)
            reference = suffix(env, act, obs, draws, step)
            timings["replay"] += time.perf_counter() - started
            del env.env.successes[previous_successes:]
            started = time.perf_counter()
            obs = point.restore(env)
            if fingerprint(env, obs) != states[step]:
                disagreements.append(dict(branch=branch, prefix=step, time=step, field="snapshot_fingerprint"))
            actual = suffix(env, act, obs, draws, step)
            timings["snapshot"] += time.perf_counter() - started
            steps_saved += step if branch else 0
            del env.env.successes[previous_successes:]
            fields = ("physical_and_observation", "action", "reward", "success", "done")
            difference = next(((index, name) for index, (left, right) in enumerate(zip(reference, actual), step + 1)
                               for name, a, b in zip(fields, left, right) if a != b), None)
            if difference:
                disagreements.append(dict(branch=branch, prefix=step, time=difference[0], field=difference[1]))
    return dict(scene_seed=int(scene), mismatches=disagreements, saved_prefix_steps=steps_saved, seconds=timings)


def main():
    from continualworld import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scenarios", type=int, default=16)
    parser.add_argument("--branches", type=int, default=2)
    parser.add_argument("--scenario-seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.scenarios, args.branches) <= 0 or args.out.exists():
        parser.error("choose positive scene and branch counts and a new output file")
    generator = np.random.default_rng(args.scenario_seed)
    evaluations = {}
    for index, task in enumerate(TASKS):
        env = feedback_wrapper(envs.get_single_env(task, index, len(TASKS)), envs.MW_OBS_LEN)
        actor, _, source = load_policy(args.run, env, list(TASKS))
        scene_seeds = generator.choice(2 ** 31, args.scenarios, replace=False)
        try:
            rows = [compare(env, actor, scene, generator, envs.META_WORLD_TIME_HORIZON, args.branches)
                    for scene in scene_seeds]
        finally:
            env.close()
        evaluations[task] = dict(trajectory_pairs=len(rows) * len(PROBE_STEPS) * args.branches,
                                 mismatches=sum(len(row["mismatches"]) for row in rows),
                                 saved_prefix_steps=sum(row["saved_prefix_steps"] for row in rows),
                                 timed_seconds={key: sum(row["seconds"][key] for row in rows)
                                                for key in ("replay", "snapshot")}, scenes=rows)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(source=source, scenario_seed=args.scenario_seed, probe_steps=PROBE_STEPS, branches=args.branches,
                       results=evaluations, fingerprint_scheme=FINGERPRINT_SCHEME), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({task: {key: value for key, value in record.items() if key != "scenes"}
                      for task, record in evaluations.items()}, indent=2))


if __name__ == "__main__":
    main()
