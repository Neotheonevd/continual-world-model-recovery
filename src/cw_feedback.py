"""Run feedback-conditioned actor adaptation in the official CW task stream."""

import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import gym
import numpy as np
import tensorflow as tf


CURVATURE_MODES = ("quadratic", "quadratic-shuffled")
DIRECTIONAL_MODES = ("directional", "direction-shuffled", *CURVATURE_MODES)
ANCHOR_MODES = ("sensitive", "matched", *DIRECTIONAL_MODES)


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
    parser.add_argument("--core-step-scale", type=float, default=1.0)
    parser.add_argument("--anchor-mode", choices=ANCHOR_MODES)
    parser.add_argument("--anchor-data", type=Path)
    parser.add_argument("--anchor-step-projection", action="store_true")
    experiment, remaining = parser.parse_known_args()
    if not 0 < experiment.core_step_scale <= 1:
        parser.error("the core step scale must be in (0, 1]")
    if experiment.core_step_scale != 1 and experiment.feedback_arm != "update":
        parser.error("the core step scale is only used in the update arm")
    if bool(experiment.anchor_mode) != bool(experiment.anchor_data):
        parser.error("anchor mode and data must be specified together")
    if experiment.anchor_step_projection and experiment.anchor_mode is None:
        parser.error("step projection requires an anchor arm")
    uses_curvature = experiment.anchor_mode in CURVATURE_MODES
    if uses_curvature and not experiment.anchor_step_projection:
        parser.error("quadratic anchors require the comparable step projection")
    if experiment.anchor_mode and (experiment.feedback_arm != "update" or experiment.core_step_scale != 1):
        parser.error("the anchor experiment uses the ordinary feedback update optimizer")
    upstream = Path(os.environ["CW_UPSTREAM"]).resolve(strict=True)
    sys.path.insert(0, str(upstream))
    import run_cl
    from continualworld import envs
    from continualworld.sac import models
    from continualworld.sac.sac import SAC
    from cw_checkpoint import build_logger
    from cw_resumable import enable

    tf.keras.optimizers.Adam = tf.keras.optimizers.legacy.Adam
    anchor_hash = None
    anchor_weight = 0.5
    uses_direction = experiment.anchor_mode in DIRECTIONAL_MODES
    if experiment.anchor_step_projection:
        from cw_directional_update import bounded_correction
    if experiment.anchor_mode:
        archive = experiment.anchor_data.read_bytes()
        anchor_hash = hashlib.sha256(archive).hexdigest()
        with np.load(io.BytesIO(archive), allow_pickle=False) as data:
            observations, means, log_stds = (data[name] for name in ("observations", "means", "log_stds"))
            directions = data["directions"] if uses_direction else None
            curvature = data["curvature"] if uses_curvature else None
        replay_size = len(observations)
        expected_width = envs.MW_OBS_LEN + envs.MW_ACT_LEN + 3 + 2
        if (replay_size < 24 or observations.shape != (replay_size, 2, expected_width)
                or means.shape != (replay_size, 2, envs.MW_ACT_LEN) or log_stds.shape != means.shape
                or any(array.dtype != np.float32 or not np.isfinite(array).all()
                       for array in (observations, means, log_stds))):
            parser.error("invalid paired old-policy anchor data")
        arm_index = int(experiment.anchor_mode == "matched")
        anchor_obs, anchor_mu, anchor_log_std = (
            tf.constant(array[:, arm_index]) for array in (observations, means, log_stds)
        )
        if uses_direction:
            from cw_directional_update import action_moments, action_quadrature, protection_loss

            if (directions.shape != means.shape or directions.dtype != np.float32
                    or not np.allclose(np.linalg.norm(directions, axis=-1), 1, atol=1e-5)):
                parser.error("expected a unit action direction for each paired anchor")
            quadrature = action_quadrature()
            anchor_direction = tf.constant(directions[:, int(experiment.anchor_mode == "direction-shuffled")])
            anchor_action, variance = action_moments(anchor_mu, anchor_log_std, quadrature)
            anchor_variance = tf.maximum(tf.reduce_sum(tf.square(anchor_direction) * variance, axis=-1), 1e-4)
            if uses_curvature:
                if curvature.shape != means.shape or curvature.dtype != np.float32 or not np.isfinite(curvature).all():
                    parser.error("expected an audited diagonal curvature for each anchor")
                anchor_curvature = tf.constant(curvature[:, CURVATURE_MODES.index(experiment.anchor_mode)])
                anchor_action_variance = variance

    class FeedbackSAC(SAC):
        def get_learn_on_batch(self, current_task_idx):
            self.core_step_scale = experiment.core_step_scale if current_task_idx > 0 else 1.0
            self.anchor_active = experiment.anchor_mode is not None and current_task_idx == 1
            if self.anchor_active and experiment.anchor_step_projection:
                return self.projected_learner(current_task_idx)
            return super().get_learn_on_batch(current_task_idx)

        def get_gradients(self, seq_idx, obs, next_obs, actions, rewards, done):
            gradients, metrics = super().get_gradients(seq_idx, obs, next_obs, actions, rewards, done)
            if not self.anchor_active:
                return gradients, metrics
            regularizer, penalty = self.anchor_gradients()
            actor_gradients, critic_gradients, alpha_gradient = gradients
            metrics["reg_loss"] = metrics["reg_loss"] + penalty
            return ([update + anchor for update, anchor in zip(actor_gradients, regularizer)],
                    critic_gradients, alpha_gradient), metrics

        def anchor_gradients(self):
            # The actor step counter is durable, so anchor choices reproduce on resume.
            draw_seed = tf.stack([tf.constant(39113, tf.int32), tf.cast(self.actor.noise_draws, tf.int32)])
            indices = tf.random.stateless_uniform((32,), draw_seed, maxval=replay_size, dtype=tf.int32,
                                                  alg="philox")
            states, old_mu, old_log_std = (tf.gather(data, indices) for data in
                                           (anchor_obs, anchor_mu, anchor_log_std))
            trainable = self.actor.trainable_variables
            with tf.GradientTape() as tape:
                features = self.actor.core(states[:, :models.MW_OBS_LEN] if self.actor.hide_task_id else states)
                mu = models._choose_head(self.actor.head_mu(features), states, self.actor.num_heads)
                log_std = models._choose_head(self.actor.head_log_std(features), states, self.actor.num_heads)
                log_std = tf.clip_by_value(log_std, models.LOG_STD_MIN, models.LOG_STD_MAX)
                if uses_direction:
                    direction, old_action, variance = (tf.gather(data, indices) for data in
                                                       (anchor_direction, anchor_action, anchor_variance))
                    second_order = ()
                    if uses_curvature:
                        second_order = tuple(tf.gather(data, indices)
                                             for data in (anchor_curvature, anchor_action_variance))
                    penalty = anchor_weight * protection_loss(mu, log_std, old_log_std, direction,
                                                              old_action, variance, quadrature, *second_order)
                else:
                    # Tanh and action scaling preserve the KL of the Gaussian policies.
                    kl = log_std - old_log_std + 0.5 * (
                        tf.exp(2 * (old_log_std - log_std)) + tf.square((old_mu - mu) * tf.exp(-log_std)) - 1
                    )
                    penalty = anchor_weight * tf.reduce_mean(kl)
            return tape.gradient(penalty, trainable), penalty

        def projected_learner(self, current_task_idx):
            @tf.function(jit_compile=mode == "xla")
            def learn(seq_idx, batch, episodic_batch=None):
                gradients, metrics = super(FeedbackSAC, self).get_gradients(seq_idx, **batch)
                risk_gradient, penalty = self.anchor_gradients()
                gradients = self.adjust_gradients(*gradients, current_task_idx=current_task_idx, metrics=metrics,
                                                  episodic_batch=episodic_batch)
                if self.clipnorm is not None:
                    actor_gradients, critic_gradients, alpha_gradient = gradients
                    gradients = (tf.clip_by_global_norm(actor_gradients, self.clipnorm)[0],
                                 tf.clip_by_global_norm(critic_gradients, self.clipnorm)[0],
                                 tf.clip_by_norm(alpha_gradient, self.clipnorm))
                variables = self.actor.trainable_variables
                before = [tf.identity(variable) for variable in variables]
                with tf.control_dependencies([*before, *risk_gradient]):
                    super(FeedbackSAC, self).apply_update(*gradients)
                displacement = [variable - original for variable, original in zip(variables, before)]
                correction = bounded_correction(displacement, risk_gradient)
                for variable, delta in zip(variables, correction):
                    variable.assign_sub(delta)
                metrics["reg_loss"] = metrics["reg_loss"] + penalty
                return metrics

            return learn

        def apply_update(self, actor_gradients, critic_gradients, alpha_gradient):
            if self.core_step_scale == 1.0:
                return super().apply_update(actor_gradients, critic_gradients, alpha_gradient)

            variables = self.actor.core.trainable_variables
            before = [tf.identity(variable) for variable in variables]
            with tf.control_dependencies(before):
                super().apply_update(actor_gradients, critic_gradients, alpha_gradient)
            for variable, original in zip(variables, before):
                # Scale the actual Adam displacement while preserving its moments.
                variable.assign(original + self.core_step_scale * (variable - original))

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
    if experiment.anchor_mode and (mode == "official" or len(options.get("task_list") or ()) != 2):
        parser.error("the anchor experiment requires two explicitly named tasks and a seeded learner")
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

    outputs = options.pop("logger_output")
    config = {**options, "feedback_arm": experiment.feedback_arm}
    if os.environ.get("CW_LAST_TASK_STEPS"):
        config["last_task_steps"] = int(os.environ["CW_LAST_TASK_STEPS"])
    if experiment.core_step_scale != 1.0:
        config["core_step_scale"] = experiment.core_step_scale
    if experiment.anchor_mode:
        config.update(anchor_mode=experiment.anchor_mode, anchor_sha256=anchor_hash, anchor_weight=anchor_weight)
    if experiment.anchor_step_projection:
        config["anchor_step_projection"] = True
    logger = build_logger(
        run_cl.EpochLogger,
        outputs,
        config=config,
        group_id=options.pop("group_id"),
    )
    # The official runner logs its own constructor configuration.
    (Path(logger.output_dir) / "feedback_arm.json").write_text(
        json.dumps({"arm": experiment.feedback_arm, "core_step_scale": experiment.core_step_scale}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    run_cl.main(logger, **options)


if __name__ == "__main__":
    main()
