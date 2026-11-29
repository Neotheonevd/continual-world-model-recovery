"""Optional compiled SAC learner with a reproducible policy-sampling stream."""

import tensorflow as tf


def configure(seed, use_xla):
    from continualworld.sac import models
    from continualworld.sac.sac import SAC

    class SeededActor(models.MlpActor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.noise_draws = self.add_weight(
                name="noise_draws", shape=(), dtype=tf.int64, initializer="zeros", trainable=False,
            )

        def call(self, obs):
            shared_input = obs[:, :models.MW_OBS_LEN] if self.hide_task_id else obs
            features = self.core(shared_input)
            mean = self.head_mu(features)
            log_std = self.head_log_std(features)
            if self.num_heads > 1:
                mean = models._choose_head(mean, obs, self.num_heads)
                log_std = models._choose_head(log_std, obs, self.num_heads)
            log_std = tf.clip_by_value(log_std, models.LOG_STD_MIN, models.LOG_STD_MAX)
            # XLA's implicit random stream can ignore TF's global seed. Keep one
            # explicitly indexed stream for this actor, including rollout calls.
            draw_number = tf.cast(self.noise_draws.assign_add(1), tf.int32)
            draw_seed = tf.stack([tf.constant(seed, tf.int32), draw_number])
            noise = tf.random.stateless_normal(tf.shape(mean), draw_seed, alg="philox")
            action = mean + tf.exp(log_std) * noise
            log_prob = models.gaussian_likelihood(action, mean, log_std)
            mean, action, log_prob = models.apply_squashing_func(mean, action, log_prob)
            scale = self.action_space.high[0]
            return mean * scale, log_std, action * scale, log_prob

    if use_xla:
        original_update_function = SAC.get_learn_on_batch

        def compiled_update_function(agent, task):
            official = original_update_function(agent, task)
            return tf.function(official.python_function, jit_compile=True)

        SAC.get_learn_on_batch = compiled_update_function
    return SeededActor
