"""One-sided action drift penalty for future task completion."""

import numpy as np
import tensorflow as tf


def action_quadrature():
    nodes, weights = np.polynomial.hermite.hermgauss(12)
    nodes = tf.constant(np.sqrt(2) * nodes, tf.float32)[:, None, None]
    probabilities = tf.constant(weights / np.sqrt(np.pi), tf.float32)[:, None, None]
    return nodes, probabilities


def action_moments(mu, log_std, quadrature):
    nodes, probabilities = quadrature
    actions = tf.tanh(mu[None] + tf.exp(log_std)[None] * nodes)
    mean = tf.reduce_sum(probabilities * actions, axis=0)
    variance = tf.reduce_sum(probabilities * tf.square(actions - mean[None]), axis=0)
    return mean, variance


def protection_loss(mu, log_std, old_log_std, direction, old_action, projected_variance, quadrature):
    action, _ = action_moments(mu, log_std, quadrature)
    harmful = tf.nn.relu(tf.reduce_sum(direction * (action - old_action), axis=-1))
    dimension = tf.cast(tf.shape(mu)[-1], mu.dtype)
    mean_cost = tf.reduce_mean(0.5 * tf.square(harmful) / projected_variance) / dimension
    log_ratio = old_log_std - log_std
    variance_cost = tf.reduce_mean(0.5 * tf.math.expm1(2 * log_ratio) - log_ratio)
    return mean_cost + variance_cost
