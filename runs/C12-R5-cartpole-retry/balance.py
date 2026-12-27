"""Test whether preserving a predicted viability margin lowers actual failures."""

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch.func import functional_call, jacrev

from adaptation import CONFIG as BASE, arguments, run_matrix
from protection import flatten, project, unpack


CONFIG = {**BASE, "families": ["inverted_pendulum"],
          "seeds": [431, 433, 439, 443, 449, 457, 461, 463],
          "old_regimes": [-0.8, -0.35, 0.05], "future_regimes": [0.4, 0.7, 1.0],
          "train_steps": 144, "mpc_steps": 24, "mpc_trials_per_regime": 24}


def create():
    return gym.make("InvertedPendulum-v5", render_mode=None, frame_skip=2).unwrapped


def configure(env, cue):
    env.model.dof_damping[:] = np.exp(0.7 * cue)
    env.model.actuator_gear[:, 0] = 100.0 * (1 + 0.38 * cue)


def load(env, row):
    env.data.qacc_warmstart[:] = 0
    env.set_state(row[:2], row[2:])


def read(env):
    return np.concatenate((env.data.qpos, env.data.qvel))


def start_states(count, rng):
    span = np.array([0.32, 0.18, 0.32, 0.48])
    return rng.uniform(-span, span, size=(count, 4))


def simulate(env, action):
    env.do_simulation(3.0 * action[:1], env.frame_skip)
    return read(env)


def sample(family, horizon, count, branches, cue, seed, device):
    generator = np.random.default_rng(seed)
    initial = start_states(count, generator)
    controls = generator.uniform(-1, 1, size=(count, branches, horizon, 2))
    controls[..., 1] = 0
    observed = np.empty((count, branches, horizon + 1, 4), dtype=np.float32)
    env = create()
    try:
        configure(env, cue)
        for i, state in enumerate(initial):
            for k, series in enumerate(controls[i]):
                load(env, state)
                observed[i, k, 0] = state
                for t, action in enumerate(series, start=1):
                    observed[i, k, t] = simulate(env, action)
    finally:
        env.close()
    arrays = (observed, controls, np.full((count, branches, 1), cue), np.zeros((count, 2)))
    return tuple(torch.as_tensor(x, device=device, dtype=torch.float32) for x in arrays)


def endpoint_cost(state, goal):
    return (state[..., 1] / 0.2).square() + 0.12 * state[..., 0].square() + 0.01 * (
        state[..., 2:].square().sum(-1))


def path(net, params, state, controls, cue):
    points = []
    for t in range(controls.shape[-2]):
        state = functional_call(net, params, (state, controls[:, :, t], cue))
        points.append(state)
    return torch.stack(points, dim=-2)


def path_risk(path_states):
    squared_angle = (path_states[..., 1] / 0.2).square()
    return torch.logsumexp(20.0 * squared_angle, dim=-1) / 20.0


def path_cost(path_states):
    return path_risk(path_states) + 0.17 * endpoint_cost(path_states[..., -1, :], None)


def select_and_project(net, params, delta, support, adaptation, cfg, mode, *,
                       risk_fn=path_risk, cost_fn=path_cost):
    states, controls, cue, goals = support
    base = flatten(params).detach()
    x = states[:, :, 0]
    with torch.no_grad():
        before = path(net, params, x, controls, cue)
        after = path(net, unpack(base + delta, params), x, controls, cue)
        base_cost = cost_fn(before)
        winners = base_cost.argmin(-1, keepdim=True)
        if mode == "viability":
            margin = 1.0 - risk_fn(before)
            slide = risk_fn(after) - risk_fn(before)
            eligible = margin > 1e-6
            winning = torch.zeros_like(eligible).scatter_(1, winners, True)
            risk = (slide / margin.clamp_min(1e-6)).masked_fill(~(eligible & winning), -torch.inf)
        else:
            margin = base_cost - base_cost.gather(1, winners)
            slide = cost_fn(after) - base_cost
            relative = slide.gather(1, winners) - slide
            risk = (relative / margin.clamp_min(1e-6)).masked_fill(margin <= 1e-6, -torch.inf)
        scores, candidates = risk.max(-1)
        n = min(cfg["guard_count"], int(torch.isfinite(scores).sum()))
        if not n:
            return delta, 0.0
        indices = scores.topk(n).indices
        primary = candidates[indices]
        incumbent = winners[indices, 0]
        baseline_margin = margin[indices, primary]
        pair = torch.stack((incumbent, primary), dim=1)
        slices = torch.gather(controls[indices], 1, pair[:, :, None, None].expand(
            len(indices), 2, controls.shape[-2], controls.shape[-1]))
        x_selected = x[indices, :2]
        cue_selected = cue[indices, :2]

    def gaps(vector):
        result = path(net, unpack(vector, params), x_selected, slices, cue_selected)
        if mode == "viability":
            return 1.0 - risk_fn(result[:, 1])
        loss = cost_fn(result)
        return loss[:, 1] - loss[:, 0]

    rows = jacrev(gaps)(base)
    bounds = -(1.0 - cfg["reserve"]) * baseline_margin
    if adaptation:
        row, lower = adaptation
        rows = torch.cat((rows, row[None]))
        bounds = torch.cat((bounds, lower[None]))
    return project(delta, rows, bounds)


def guard(net, params, delta, support, adaptation, cfg):
    return {mode: select_and_project(net, params, delta, support, adaptation, cfg, mode)
            for mode in ("path_ranking", "viability")}


def plan(net, params, state, cue, rng, cfg, task_cost=path_cost, discrete=False, *,
         draws=None, return_pool=False):
    n, k, h = len(state), cfg["mpc_candidates"], cfg["mpc_horizon"]
    mean = state.new_zeros((n, 1, h, 2))
    deviation = torch.full_like(mean, 0.68)
    for i in range(cfg["mpc_iterations"]):
        z = (torch.randn((n, k, h, 2), generator=rng).to(state.device) if draws is None else draws[i])
        actions = (mean + deviation * z).clamp(-1, 1)
        actions[..., 1] = 0
        if discrete:
            actions[..., 0] = torch.where(actions[..., 0] >= 0, 1.0, -1.0)
        forecast = path(net, params, state[:, None].expand(-1, k, -1), actions,
                        cue[:, None].expand(-1, k, -1))
        elite = task_cost(forecast).topk(6, largest=False).indices
        paths = actions.gather(1, elite[:, :, None, None].expand(-1, -1, h, 2))
        mean = paths.mean(1, keepdim=True)
        deviation = paths.std(1, keepdim=True).clamp_min(0.12)
    if return_pool:
        return actions, elite[:, 0]
    return paths[:, 0, 0]


def control(net, params, family, regimes, seed, device):
    rng = np.random.default_rng(seed)
    torch_rng = torch.Generator().manual_seed(seed + 401)
    cues = np.repeat(regimes, CONFIG["mpc_trials_per_regime"])
    initial = start_states(len(cues), rng)
    envs = [create() for _ in cues]
    failed = np.zeros(len(cues), dtype=bool)
    history = []
    try:
        for env, cue, state in zip(envs, cues, initial):
            configure(env, cue)
            load(env, state)
        current = initial.copy()
        c = torch.as_tensor(cues[:, None], device=device, dtype=torch.float32)
        for _ in range(CONFIG["mpc_steps"]):
            if failed.all():
                history.append(1.0)
                continue
            obs = torch.as_tensor(current, device=device, dtype=torch.float32)
            actions = plan(net, params, obs, c, torch_rng, CONFIG).cpu().numpy()
            for idx, env in enumerate(envs):
                if not failed[idx]:
                    current[idx] = simulate(env, actions[idx])
            failed |= (np.abs(current[:, 1]) > 0.20) | ~np.isfinite(current).all(axis=1)
            history.append(float(failed.mean()))
    finally:
        for env in envs:
            env.close()
    return {"mpc_final": history[-1], "mpc_average": float(np.mean(history))}


def verify():
    import mujoco

    a, b = create(), create()
    rng = np.random.default_rng(577)
    try:
        a.reset(seed=43)
        load(b, read(a))
        configure(b, 0)
        for _ in range(25):
            control = rng.uniform(-0.9, 0.9, size=2)
            a.step(control[:1] * 3)
            observed = simulate(b, control)
            if not np.allclose(read(a), observed, rtol=1e-7, atol=1e-8):
                raise RuntimeError("Nominal dynamics do not match Gymnasium")
    finally:
        a.close()
        b.close()
    print(f"Gymnasium={gym.__version__}, MuJoCo={mujoco.__version__}, verified nominal transitions",
          flush=True)


if __name__ == "__main__":
    verify()
    run_matrix("C10-balance", CONFIG, "configs/balance.md", arguments(),
               files_extra=(Path(__file__).name,), source=sample, task_cost=endpoint_cost,
               mpc=control, special_guard=guard)
