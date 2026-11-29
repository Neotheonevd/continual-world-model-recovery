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


def protection_loss(mu, log_std, old_log_std, direction, old_action, projected_variance, quadrature,
                    curvature=None, old_variance=None):
    action, variance = action_moments(mu, log_std, quadrature)
    shift = action - old_action
    risk = direction * shift
    if curvature is not None:
        risk += 0.5 * curvature * (tf.square(shift) + variance - old_variance)
    harmful = tf.nn.relu(tf.reduce_sum(risk, axis=-1))
    dimension = tf.cast(tf.shape(mu)[-1], mu.dtype)
    mean_cost = tf.reduce_mean(0.5 * tf.square(harmful) / projected_variance) / dimension
    log_ratio = old_log_std - log_std
    variance_cost = tf.reduce_mean(0.5 * tf.math.expm1(2 * log_ratio) - log_ratio)
    return mean_cost + variance_cost


def bounded_correction(displacement, risk_gradient, maximum_fraction=0.25):
    """Return the closest risk-neutral correction allowed by the step budget."""
    dot = tf.add_n([tf.reduce_sum(delta * risk) for delta, risk in zip(displacement, risk_gradient)])
    risk_norm = tf.linalg.global_norm(risk_gradient)
    budget = maximum_fraction * tf.linalg.global_norm(displacement)
    neutralize = tf.math.divide_no_nan(tf.nn.relu(dot), tf.square(risk_norm))
    limit = tf.math.divide_no_nan(budget, risk_norm)
    coefficient = tf.minimum(neutralize, limit)
    return tuple(coefficient * gradient for gradient in risk_gradient)
