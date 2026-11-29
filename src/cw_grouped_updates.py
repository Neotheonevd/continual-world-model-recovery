"""Compile sequential replay updates into one call for the plain CW SAC runner."""

import numpy as np
import tensorflow as tf

from cw_checkpoint import REPLAY_FIELDS


LOGGED_METRICS = {
    "q1": "train/q1_vals", "q2": "train/q2_vals", "logp_pi": "train/log_pi",
    "pi_loss": "train/loss_pi", "q1_loss": "train/loss_q1", "q2_loss": "train/loss_q2",
    "reg_loss": "train/loss_reg", "agem_violation": "train/agem_violation",
}


def compile_group(agent):
    if agent.use_popart:
        raise ValueError("Grouped learner metrics support plain CW SAC without PopArt")
    update = agent.learn_on_batch.python_function
    outputs = {metric: tf.TensorSpec((), tf.float32) for metric in LOGGED_METRICS}
    outputs["agem_violation"] = tf.TensorSpec((), tf.int32)
    outputs.update({metric: tf.TensorSpec((agent.batch_size,), tf.float32)
                    for metric in ("q1", "q2", "logp_pi")})
    if agent.auto_alpha:
        outputs["alpha"] = tf.TensorSpec((agent.num_tasks,), tf.float32)

    @tf.function(jit_compile=True)
    def train(seq_idx, batches):
        def step(batch):
            result = update(seq_idx, batch)
            if agent.auto_alpha:
                result["alpha"] = tf.exp(agent.all_log_alpha[:, 0])
            return result

        return tf.map_fn(step, batches, fn_output_signature=outputs, parallel_iterations=1)

    return train


def train_group(agent, grouped_update, seq_idx, size):
    replay = agent.replay_buffer
    indices = np.random.randint(0, replay.size, size=(size, agent.batch_size))
    batches = {name.removesuffix("_buf"): tf.convert_to_tensor(getattr(replay, name)[indices])
               for name in REPLAY_FIELDS}
    results = grouped_update(seq_idx, batches)
    logged = {name: results[metric] for metric, name in LOGGED_METRICS.items()}
    if agent.auto_alpha:
        logged.update({f"train/alpha/{i}": results["alpha"][:, i] for i in range(agent.num_tasks)})
    agent.logger.store(logged)
