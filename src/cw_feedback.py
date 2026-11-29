"""Run feedback-conditioned actor adaptation in the official CW task stream."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import gym
import numpy as np
import tensorflow as tf


def feedback_wrapper(gym_env, observation_width, feedback_enabled=True):
    """Keep official state and task ID, inserting only past-action feedback."""

    class Feedback(gym.Wrapper):
        def __init__(self, wrapped):
            super().__init__(wrapped)
            original_space = wrapped.observation_space
            self.width = wrapped.action_space.shape[0] + 3
            low = np.insert(original_space.low, observation_width, np.full(self.width, -1.0))
            high = np.insert(original_space.high, observation_width, np.full(self.width, 1.0))
            self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)
            self.previous_hand = None
            self.name = wrapped.name

        def _encode(self, observation, action=None):
            hand = np.asarray(observation[:3], dtype=np.float32)
            feedback = np.zeros(self.width, dtype=np.float32)
            if action is not None and feedback_enabled:
                feedback[:3] = np.clip((hand - self.previous_hand) / 0.05, -1.0, 1.0)
                feedback[3:] = np.asarray(action, dtype=np.float32)
            self.previous_hand = hand.copy()
            return np.concatenate(
                (observation[:observation_width], feedback, observation[observation_width:])
            ).astype(np.float32)

        def reset(self, **kwargs):
            return self._encode(self.env.reset(**kwargs))

        def step(self, action):
            observation, reward, done, info = self.env.step(action)
            return self._encode(observation, action), reward, done, info

    return Feedback(gym_env)


def actor_core_hash(actor):
    digest = hashlib.sha256()
    for variable in actor.core.weights:
        digest.update(variable.numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--feedback-arm", choices=("update", "frozen", "zero"), required=True)
    experiment, remaining = parser.parse_known_args()
    upstream = Path(os.environ["CW_UPSTREAM"]).resolve(strict=True)
    sys.path.insert(0, str(upstream))
    import run_cl
    from continualworld import envs
    from continualworld.sac import models
    from continualworld.sac.sac import SAC
    from cw_checkpoint import build_logger
    from cw_resumable import enable

    tf.keras.optimizers.Adam = tf.keras.optimizers.legacy.Adam

    class FeedbackSAC(SAC):
        def _record_core(self, event, task):
            record = {
                "event": event,
                "task": task,
                "trainable": self.actor.core.trainable,
                "sha256": actor_core_hash(self.actor),
                "trainable_parameters": int(sum(np.prod(v.shape) for v in self.actor.trainable_variables)),
            }
            path = Path(self.logger.output_dir) / "actor_core.jsonl"
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")

        def on_task_start(self, current_task_idx):
            if current_task_idx == 1 and experiment.feedback_arm == "frozen":
                # Keras removes the variables from Adam's variable list, including momentum updates.
                self.actor.core.trainable = False
            self._record_core("start", current_task_idx)

        def on_task_end(self, current_task_idx):
            self._record_core("end", current_task_idx)

    def wrap(original):
        def make_environment(*args, **kwargs):
            return feedback_wrapper(
                original(*args, **kwargs), envs.MW_OBS_LEN, experiment.feedback_arm != "zero"
            )

        return make_environment

    options = vars(run_cl.cl_parse_args(remaining))
    if options["cl_method"] is not None or not options["multihead_archs"]:
        parser.error("the feedback comparison requires the official multi-head SAC architecture")

    mode = os.environ.get("CW_LEARNER", "official")
    if mode not in ("official", "seeded-graph", "xla"):
        parser.error(f"unknown learner mode {mode}")
    if mode != "official":
        if options["seed"] is None:
            parser.error("the compiled learner requires an explicit seed")
        from cw_accelerated import configure

        run_cl.MlpActor = configure(options["seed"], mode == "xla")
    Path("learner_mode.txt").write_text(mode + "\n", encoding="utf-8")

    # Preserve the official one-hot suffix and its use only for selecting the head.
    models.MW_OBS_LEN = envs.MW_OBS_LEN + envs.MW_ACT_LEN + 3
    run_cl.get_cl_env = wrap(run_cl.get_cl_env)
    run_cl.get_single_env = wrap(run_cl.get_single_env)
    agent_cls = enable(FeedbackSAC)
    run_cl.get_sac_class = lambda unused_method: agent_cls

    logger = build_logger(
        run_cl.EpochLogger,
        options.pop("logger_output"),
        config={**options, "feedback_arm": experiment.feedback_arm},
        group_id=options.pop("group_id"),
    )
    # The official runner logs its own constructor configuration.
    (Path(logger.output_dir) / "feedback_arm.json").write_text(
        json.dumps({"arm": experiment.feedback_arm}, indent=2) + "\n", encoding="utf-8"
    )
    run_cl.main(logger, **options)


if __name__ == "__main__":
    main()
