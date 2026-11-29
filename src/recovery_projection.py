"""Nearest categorical repair under a bounded expected recovery cost."""

import math

import torch


@torch.no_grad()
def project_risk(logits, old_probabilities, costs, iterations=18, tolerance=1e-6, allowed=None):
    """Return the information projection of the current policy at each decision."""
    if allowed is None:
        allowed = torch.ones_like(costs, dtype=torch.bool)
    cost = costs - costs.masked_fill(~allowed, torch.inf).min(dim=-1, keepdim=True).values
    cost = cost.masked_fill(~allowed, 0)
    limit = (old_probabilities * cost).sum(dim=-1, keepdim=True) + tolerance
    logits = logits.masked_fill(~allowed, -torch.inf)
    current = logits.softmax(dim=-1)
    violates = (current * cost).sum(dim=-1, keepdim=True) > limit

    separation = cost.masked_fill(cost <= 0, torch.inf).min(dim=-1, keepdim=True).values
    spread = logits.max(dim=-1, keepdim=True).values - logits.masked_fill(~allowed, torch.inf).min(
        dim=-1, keepdim=True).values
    right = (spread + math.log(cost.shape[-1] / tolerance)) / separation
    left = torch.zeros_like(right)
    for _ in range(iterations):
        middle = (left + right) / 2
        candidate = (logits - middle * cost).softmax(dim=-1)
        excessive = (candidate * cost).sum(dim=-1, keepdim=True) > limit
        left = torch.where(excessive, middle, left)
        right = torch.where(excessive, right, middle)

    repaired = (logits - right * cost).softmax(dim=-1)
    return torch.where(violates, repaired, current)


@torch.no_grad()
def project_conditional_risk(logits, old_logits, failure, timing):
    """Reallocate failed actions without changing the terminal projection's success mass."""
    terminal = project_risk(logits, old_logits.softmax(-1), failure.to(timing.dtype))
    # Keep a nonempty softmax domain even for rows where the failing mass is zero.
    allowed = failure | ~failure.any(dim=-1, keepdim=True)
    old_failed = old_logits.masked_fill(~allowed, -torch.inf).softmax(-1)
    repaired = project_risk(logits, old_failed, timing, allowed=allowed)
    mass = (terminal * failure).sum(dim=-1, keepdim=True)
    return torch.where(failure, mass * repaired, terminal)
