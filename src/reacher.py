"""Stress-test on the Gymnasium Reacher v5 physics asset with dynamics shifts."""

import os
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch

from adaptation import CONFIG as PROFILES, arguments, cem_plan, run_matrix


CONFIG = {
    **PROFILES, "families": ["reacher"], "seeds": [127, 131, 137, 139, 149, 151, 157, 163],
    "old_regimes": [-0.8, -0.35, 0.05], "future_regimes": [0.4, 0.7, 1.0],
    "train_steps": 112,
}
LINK0, LINK1 = 0.10, 0.11
VELOCITY_SCALE = 0.10


def create():
    return gym.make("Reacher-v5", render_mode=None, frame_skip=2).unwrapped


def configure(env, cue):
    env.model.dof_damping[:2] = np.exp(0.85 * cue) * np.array([1., 1.])
    env.model.actuator_gear[:, 0] = 200.0 * np.array([1.0 + 0.38 * cue, 1.0 - 0.27 * cue])


def load_state(env, x):
    qpos = np.zeros(4)
    qvel = np.zeros(4)
    qpos[:2] = x[:2]
    qvel[:2] = x[2:] / VELOCITY_SCALE
    env.data.qacc_warmstart[:] = 0
    env.set_state(qpos, qvel)


def read_state(env):
    return np.concatenate((env.data.qpos[:2], VELOCITY_SCALE * env.data.qvel[:2]))


def geometry(state):
    a, b = state[..., 0], state[..., 1]
    return torch.stack((LINK0 * a.cos() + LINK1 * (a + b).cos(),
                        LINK0 * a.sin() + LINK1 * (a + b).sin()), dim=-1)


def cost(state, goal):
    return (geometry(state) - goal[:, None]).square().sum(-1)


def make_start(n, rng):
    start = rng.uniform(-0.8, 0.8, size=(n, 4))
    start[:, 2:] *= 0.07
    angle = rng.uniform(-np.pi, np.pi, size=n)
    radius = 0.19 * rng.random(n) ** 0.5
    goals = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return start, goals


def sample(family, horizon, count, branches, cue, seed, device):
    generator = np.random.default_rng(seed)
    xs, goals = make_start(count, generator)
    actions = generator.uniform(-1, 1, (count, branches, horizon, 2))
    data = np.empty((count, branches, horizon + 1, 4), dtype=np.float32)
    env = create()
    try:
        configure(env, cue)
        for i, x in enumerate(xs):
            for k, path in enumerate(actions[i]):
                load_state(env, x)
                data[i, k, 0] = x
                for t, a in enumerate(path, start=1):
                    env.do_simulation(a, env.frame_skip)
                    data[i, k, t] = read_state(env)
    finally:
        env.close()
    tensors = (data, actions, np.full((count, branches, 1), cue), goals)
    return tuple(torch.as_tensor(v, dtype=torch.float32, device=device) for v in tensors)


def mpc(net, params, family, regimes, seed, device):
    rng = np.random.default_rng(seed)
    torch_rng = torch.Generator().manual_seed(seed + 211)
    n = CONFIG["mpc_trials_per_regime"]
    start, targets = make_start(n * len(regimes), rng)
    goals = torch.as_tensor(targets, device=device, dtype=torch.float32)
    regimes = np.repeat(regimes, n)
    cues = torch.as_tensor(regimes, device=device, dtype=torch.float32)[:, None]
    envs = [create() for _ in start]
    history = []
    try:
        for env, cue, x in zip(envs, regimes, start):
            configure(env, cue)
            load_state(env, x)
        state = torch.as_tensor(start, device=device, dtype=torch.float32)
        for _ in range(CONFIG["mpc_steps"]):
            acts = cem_plan(net, params, state, cues, goals, torch_rng, CONFIG, cost)
            states = []
            for env, act in zip(envs, acts.cpu().numpy()):
                env.do_simulation(act, env.frame_skip)
                states.append(read_state(env))
            state = torch.as_tensor(np.array(states), device=device, dtype=torch.float32)
            history.append(cost(state[:, None], goals).mean().item())
    finally:
        for env in envs:
            env.close()
    return {"mpc_final": history[-1], "mpc_average": float(np.mean(history))}


def verify_nominal():
    rng = np.random.default_rng(668)
    a, b = create(), create()
    try:
        a.reset(seed=13)
        b.reset(seed=13)
        x = read_state(a)
        configure(b, 0)
        load_state(b, x)
        for _ in range(25):
            u = rng.uniform(-1, 1, 2)
            a.step(u)
            b.do_simulation(u, b.frame_skip)
            if not np.allclose(read_state(a), read_state(b), rtol=1e-7, atol=1e-8):
                raise RuntimeError("Nominal physics parity failure")
            xy = geometry(torch.tensor(read_state(b))).numpy()
            mujoco.mj_forward(b.model, b.data)
            if not np.allclose(xy, b.get_body_com("fingertip")[:2], atol=1e-7):
                raise RuntimeError("Analytic fingertip differs from MuJoCo geometry")
    finally:
        a.close()
        b.close()
    print(f"Gymnasium={gym.__version__} MuJoCo={mujoco.__version__}, verified nominal transitions", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    verify_nominal()
    run_matrix("C04-reacher", CONFIG, "configs/reacher.md", arguments(),
               files_extra=(Path(__file__).name,), source=sample, task_cost=cost, mpc=mpc)
