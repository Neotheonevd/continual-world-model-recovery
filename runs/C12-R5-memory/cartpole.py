"""Evaluate action-margin protection under CartPole's discrete action interface."""

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from adaptation import arguments, run_matrix
from balance import CONFIG as BALANCE, plan, select_and_project


CONFIG = {**BALANCE, "families": ["cartpole"], "seeds": [491, 499, 503, 509, 521, 523, 541, 547],
          "old_regimes": [-0.65, -0.28, 0.05], "future_regimes": [0.28, 0.58, 0.9]}
ANGLE = 12.0 * np.pi / 180.0
POSITION = 2.4
ORDER = [0, 2, 1, 3]


def create(cue):
    env = gym.make("CartPole-v1").unwrapped
    env.gravity *= 1.0 + 0.20 * cue
    env.force_mag *= 1.0 + 0.30 * cue
    return env


def initial(count, rng):
    radius = np.array([1.95, 0.185, 0.6, 0.85])
    return rng.uniform(-radius, radius, size=(count, 4))


def sample(family, horizon, count, branches, cue, seed, device):
    rng = np.random.default_rng(seed)
    start = initial(count, rng)
    signs = 2 * rng.integers(0, 2, size=(count, branches, horizon)) - 1
    controls = np.stack((signs, np.zeros_like(signs)), axis=-1)
    states = np.empty((count, branches, horizon + 1, 4), dtype=np.float32)
    env = create(cue)
    try:
        for i, s in enumerate(start):
            for k, policy in enumerate(signs[i]):
                env.state = s[ORDER].copy()
                states[i, k, 0] = s
                for t, action in enumerate(policy, start=1):
                    # Drive the original Euler dynamics even beyond the stopping threshold.
                    env.steps_beyond_terminated = None
                    obs, _, _, _, _ = env.step(int(action > 0))
                    states[i, k, t] = obs[ORDER]
    finally:
        env.close()
    values = (states, controls, np.full((count, branches, 1), cue), np.zeros((count, 2)))
    return tuple(torch.as_tensor(x, dtype=torch.float32, device=device) for x in values)


def violation(state):
    return torch.maximum((state[..., 0] / POSITION).square(), (state[..., 1] / ANGLE).square())


def endpoint(state, goal):
    return violation(state) + 0.015 * state[..., 2:].square().sum(-1)


def risk(path):
    return torch.logsumexp(20 * violation(path), dim=-1) / 20


def cost(path):
    return risk(path) + 0.17 * endpoint(path[..., -1, :], None)


def guard(net, params, delta, support, adaptation, cfg):
    return {kind: select_and_project(net, params, delta, support, adaptation, cfg, kind,
                                     risk_fn=risk, cost_fn=cost)
            for kind in ("path_ranking", "viability")}


def control(net, params, family, regimes, seed, device):
    rng = np.random.default_rng(seed)
    bits = torch.Generator().manual_seed(seed + 401)
    cues = np.repeat(regimes, CONFIG["mpc_trials_per_regime"])
    states = initial(len(cues), rng)
    c = torch.as_tensor(cues[:, None], dtype=torch.float32, device=device)
    instances = [create(cue) for cue in cues]
    failures = np.zeros(len(cues), dtype=bool)
    metric = []
    try:
        for s, env in zip(states, instances):
            env.state = s[ORDER].copy()
        for _ in range(CONFIG["mpc_steps"]):
            s = torch.as_tensor(states, dtype=torch.float32, device=device)
            actions = plan(net, params, s, c, bits, CONFIG, cost, discrete=True).cpu().numpy()
            for idx, env in enumerate(instances):
                if not failures[idx]:
                    obs, _, done, _, _ = env.step(int(actions[idx, 0] > 0))
                    failures[idx] = done
                    states[idx] = obs[ORDER]
            metric.append(float(failures.mean()))
    finally:
        for env in instances:
            env.close()
    return {"mpc_final": metric[-1], "mpc_average": float(np.mean(metric))}


if __name__ == "__main__":
    run_matrix("C12-cartpole", CONFIG, "configs/cartpole.md", arguments(),
               files_extra=(Path(__file__).name, "balance.py"), source=sample, task_cost=endpoint,
               mpc=control, special_guard=guard)
