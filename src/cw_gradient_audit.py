"""Compare actor loss gradients from a saved CW replay buffer without training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from cw_accelerated import configure
from cw_directional_update import action_moments, action_quadrature, bounded_correction, protection_loss


def assess(actor, critics, models, alpha, observations, anchor, quadrature, optimizer=None):
    states, old_mu, old_log_std, directions = anchor
    old_action, old_var = action_moments(old_mu, old_log_std, quadrature)
    projected = tf.maximum(tf.reduce_sum(tf.square(directions) * old_var[:, None], axis=-1), 1e-4)
    shared = actor.core.trainable_variables
    variables = shared if optimizer is None else actor.trainable_variables

    def anchor_losses():
        hidden = actor.core(states[:, :models.MW_OBS_LEN] if actor.hide_task_id else states)
        mu = models._choose_head(actor.head_mu(hidden), states, actor.num_heads)
        log_std = models._choose_head(actor.head_log_std(hidden), states, actor.num_heads)
        log_std = tf.clip_by_value(log_std, models.LOG_STD_MIN, models.LOG_STD_MAX)
        covariance = tf.exp(2 * (old_log_std - log_std))
        full_kl = log_std - old_log_std + .5 * (covariance + tf.square((old_mu - mu) * tf.exp(-log_std)) - 1)
        iso = .5 * tf.reduce_mean(full_kl)
        directional, shuffled = (.5 * protection_loss(mu, log_std, old_log_std, directions[:, i],
                                                      old_action, projected[:, i], quadrature)
                                  for i in range(2))
        return iso, directional, shuffled

    with tf.GradientTape(persistent=True, watch_accessed_variables=False) as tape:
        tape.watch(variables)
        _, _, command, log_probability = actor(observations)
        score = tf.minimum(*(critic(observations, command) for critic in critics))
        temperature = tf.squeeze(tf.exp(observations[:, -actor.num_heads:] @ alpha), axis=1)
        base = tf.reduce_mean(temperature * log_probability - score)
        iso, directional, shuffled = anchor_losses()
    objectives = dict(sac=base, same_state_kl=iso, directional=directional, shuffled=shuffled)
    gradients = {name: tape.gradient(loss, variables) for name, loss in objectives.items()}
    del tape
    shared_refs = {v.ref() for v in shared}
    vectors = {name: np.concatenate([grad.numpy().ravel() for var, grad in zip(variables, parts)
                                     if var.ref() in shared_refs]).astype(np.float64)
               for name, parts in gradients.items()}
    base_gradient, risk_gradient = vectors["sac"], vectors["directional"]
    scale = float(np.linalg.norm(base_gradient))
    baseline_harm = -float(np.dot(base_gradient, risk_gradient))
    measures = {}
    for name, gradient in vectors.items():
        magnitude = float(np.linalg.norm(gradient))
        measures[name] = dict(loss=float(objectives[name].numpy()), norm=magnitude, ratio=magnitude / scale,
                              cosine_sac=float(np.dot(gradient, base_gradient)) / (magnitude * scale) if magnitude else None,
                              reduction_in_sgd_risk_slope=float(np.dot(gradient, risk_gradient)))
    result = dict(sgd_baseline_risk_slope=baseline_harm, gradients=measures)
    if optimizer is not None:
        before = [tf.identity(variable) for variable in variables]
        optimizer.apply_gradients(zip(gradients["sac"], variables))
        displacement = [variable - original for variable, original in zip(variables, before)]
        risk = gradients["directional"]
        correction = bounded_correction(displacement, risk)
        after_adam = float(anchor_losses()[1].numpy())
        for variable, delta in zip(variables, correction):
            variable.assign_sub(delta)
        final_step = [variable - original for variable, original in zip(variables, before)]
        result["adam_step"] = dict(
            before=float(directional.numpy()), unprotected=after_adam, projected=float(anchor_losses()[1].numpy()),
            slope_unprotected=float(tf.add_n([tf.reduce_sum(a * b) for a, b in zip(displacement, risk)]).numpy()),
            slope_projected=float(tf.add_n([tf.reduce_sum(a * b) for a, b in zip(final_step, risk)]).numpy()),
            fraction=float(tf.math.divide_no_nan(tf.linalg.global_norm(correction), tf.linalg.global_norm(displacement)).numpy()),
        )
    return result


def main():
    from continualworld import envs
    from continualworld.sac import models
    from continualworld.utils.utils import get_activation_from_str

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adam-step-audit", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    config = json.loads(args.checkpoint.joinpath("config.json").read_bytes())
    if config.get("feedback_arm") != "update" or config["alpha"] != "auto" or config.get("use_popart"):
        raise ValueError("Expected the regular feedback SAC checkpoint with an adaptive temperature")
    task_names = config["task_list"]
    env = envs.get_single_env(task_names[0], 0, len(task_names))
    try:
        action_space = env.action_space
    finally:
        env.close()
    models.MW_OBS_LEN = envs.MW_OBS_LEN + envs.MW_ACT_LEN + 3
    width = models.MW_OBS_LEN + len(task_names)
    options = dict(hidden_sizes=config["hidden_sizes"], activation=get_activation_from_str(config["activation"]),
                   use_layer_norm=config["use_layer_norm"], num_heads=len(task_names),
                   hide_task_id=config["hide_task_id"])
    actor = configure(config["seed"], False)(input_dim=width, action_space=action_space, **options)
    critics = [models.MlpCritic(input_dim=width + envs.MW_ACT_LEN, **options) for _ in range(2)]
    alpha = tf.Variable(tf.zeros((len(task_names), 1), tf.float32), trainable=False)
    obs_zero = tf.zeros((1, width), tf.float32)
    # Build the same variables as the training checkpoint prior to restoring them.
    actor(obs_zero)
    for critic in critics:
        critic(obs_zero, tf.zeros((1, envs.MW_ACT_LEN), tf.float32))
    weights = str(args.checkpoint / "weights")
    objects = dict(actor=actor, critic1=critics[0], critic2=critics[1], alpha=alpha)
    optimizer = None
    if args.adam_step_audit:
        optimizer = tf.keras.optimizers.legacy.Adam(config["lr"])
        optimizer._create_all_weights(actor.trainable_variables + critics[0].trainable_variables
                                      + critics[1].trainable_variables + [alpha])
        objects["optimizer"] = optimizer
    checkpoint = tf.train.Checkpoint(**objects)
    checkpoint.read(weights).expect_partial().assert_existing_objects_matched()
    with np.load(args.checkpoint / "replay.npz", allow_pickle=False) as data:
        replay = data["obs_buf"]
    with np.load(args.anchors, allow_pickle=False) as data:
        anchors = tuple(data[key][:, 0] for key in ("observations", "means", "log_stds")) + (data["directions"],)
    sampler = np.random.default_rng(20261230)
    quadrature = action_quadrature()
    records = []
    for _ in range(16):
        current = replay[sampler.integers(len(replay), size=config["batch_size"])]
        indexes = sampler.integers(len(anchors[0]), size=32)
        sample = tuple(tf.convert_to_tensor(values[indexes]) for values in anchors)
        if optimizer is not None:
            checkpoint.read(weights).expect_partial().assert_existing_objects_matched()
        records.append(assess(actor, critics, models, alpha, tf.convert_to_tensor(current), sample, quadrature, optimizer))
    result = dict(checkpoint=args.checkpoint.name, anchor_sha256=hashlib.sha256(args.anchors.read_bytes()).hexdigest(),
                  replay_size=len(replay), anchor_size=len(anchors[0]), batch_size=config["batch_size"], records=records,
                  median_norm_ratio={key: float(np.median([row["gradients"][key]["ratio"] for row in records]))
                                     for key in ("same_state_kl", "directional", "shuffled")},
                  harmful_base_batches=sum(row["sgd_baseline_risk_slope"] > 0 for row in records))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["median_norm_ratio"], result["harmful_base_batches"], flush=True)


if __name__ == "__main__":
    main()
