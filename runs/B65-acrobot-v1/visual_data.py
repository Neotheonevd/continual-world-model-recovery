"""Render trajectories and produce an image-only representation for planning."""

import math

import numpy as np
import torch
from torch import nn

import balance
import cartpole


SIZE = 32
HISTORY = 6
AXIS = torch.linspace(-1, 1, SIZE)


def draw(poses, span, light=None):
    """Camera colors denote cart and tip, never the dynamics condition."""
    coords = AXIS.to(poses)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    x = poses[:, 0].clamp(-span, span) * (0.70 / span)
    theta = poses[:, 1]
    y = torch.full_like(x, 0.29)
    tipx, tipy = x + 0.42 * theta.sin(), y - 0.42 * theta.cos()
    heat = []
    for cx, cy in ((x, y), (tipx, tipy)):
        sq = (xx - cx[:, None, None]).square() + (yy - cy[:, None, None]).square()
        heat.append(torch.exp(-sq / (2 * 0.071 ** 2)))
    marks = torch.stack(heat, 1)
    vx = (tipx - x)[:, None, None]
    vy = (tipy - y)[:, None, None]
    dx, dy = xx - x[:, None, None], yy - y[:, None, None]
    t = ((dx * vx + dy * vy) / (0.42 ** 2)).clamp(0, 1)
    rod = torch.exp(-((dx - t * vx).square() + (dy - t * vy).square()) / 0.0022)
    rails = 0.16 * torch.exp(-(yy - 0.42).square() / 0.004)
    frame = torch.cat((0.83 * marks + 0.05, (0.33 * rod + rails + 0.04)[:, None]), dim=1)
    if light is not None:
        frame = (frame * light[:, :, None, None]).clamp(0, 1)
    return frame, marks


class Eye(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 12, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(12, 16, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(16, 2, 1))

    def forward(self, frames):
        return self.net(frames).flatten(2)


def pose_readout(probs, span):
    coords = AXIS.to(probs)
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    u = (probs * x.flatten()).sum(-1)
    v = (probs * y.flatten()).sum(-1)
    angle = torch.atan2(u[:, 1] - u[:, 0], v[:, 0] - v[:, 1])
    return torch.stack((u[:, 0] * (span / 0.70), angle), -1)


def train_eye(device, seed, steps=180):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    eye = Eye().to(device)
    optimizer = torch.optim.AdamW(eye.parameters(), lr=0.004)
    for _ in range(steps):
        q = torch.rand((96, 2), device=device, generator=gen) * 2 - 1
        q *= q.new_tensor((2.55, 1.18))
        light = 0.72 + 0.4 * torch.rand((96, 3), device=device, generator=gen)
        frame, heat = draw(q, 2.75, light)
        target = heat.flatten(2)
        target = target / target.sum(-1, keepdim=True)
        loss = -(eye(frame).log_softmax(-1) * target).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    eye.requires_grad_(False)
    eye.eval()
    with torch.no_grad():
        q = 2 * torch.rand((2048, 2), device=device, generator=gen) - 1
        q *= q.new_tensor((2.5, 0.22))
        f, _ = draw(q, 2.75)
        error = (pose_readout(eye(f).softmax(-1), 2.75) - q).abs().mean(dim=0)
    return eye, {"position_mae": error[0].item(), "angle_mae_rad": error[1].item()}


def span(family):
    return 1.35 if family == "inverted_pendulum" else 2.75


@torch.no_grad()
def encode(q, eye, family, device, mode="visual"):
    if mode == "native":
        return eye.encode_pose(q)
    shape = q.shape[:-1]
    pose = torch.as_tensor(q[..., :2], device=device, dtype=torch.float32).reshape(-1, 2)
    if mode == "state":
        return pose.reshape(*shape, 2)
    parts = []
    for batch in pose.split(768):
        frame, heat = draw(batch, span(family))
        if mode == "analytic":
            p = heat.flatten(2)
            probs = p / p.sum(-1, keepdim=True)
        else:
            probs = eye(frame).softmax(-1)
        parts.append(pose_readout(probs, span(family)))
    return torch.cat(parts).reshape(*shape, 2)


def features(observed):
    change = observed[..., 1:, :] - observed[..., :-1, :]
    # Normalize angle and small per-frame motion to comparable training ranges.
    return torch.cat((observed[..., 1:, :] * observed.new_tensor((0.5, 4.0)),
                      change * observed.new_tensor((4.0, 25.0))), -1)


def context(obs, prior, strategy, cue=None):
    # Branch-independent measured history, without access to the simulator's cue.
    diff = obs[..., 1:, :] - obs[..., :-1, :]
    ctx = torch.cat((diff * diff.new_tensor((7.0, 30.0)), prior[..., :1]), -1)
    if strategy == "no_actions":
        ctx = torch.cat((ctx[..., :2], torch.zeros_like(ctx[..., 2:])), -1)
    if strategy == "snapshot":
        ctx = torch.zeros_like(ctx)
    result = ctx.flatten(-2)
    if strategy in ("snapshot", "history", "no_actions"):
        return torch.cat((result, torch.zeros_like(result[..., :1])), -1)
    if strategy in ("response", "misaligned"):
        a = prior[..., 0]
        if strategy == "misaligned":
            a = a.roll(2, dims=-1)
        excitation = 0.5 * (a[..., 1:] + a[..., :-1])
        excitation = excitation - excitation.mean(dim=-1, keepdim=True)
        angular = diff[..., 1:, 1] - diff[..., :-1, 1]
        coefficient = (excitation * angular).sum(-1) / (0.03 + excitation.square().sum(-1))
        return torch.cat((result, (9 * coefficient).clamp(-4, 4)[..., None]), -1)
    if strategy == "oracle":
        return torch.cat((result, torch.full_like(result[..., :1], cue)), -1)
    raise ValueError(strategy)


def make_env(family, cue):
    if family == "inverted_pendulum":
        env = balance.create()
        balance.configure(env, cue)
        return env
    return cartpole.create(cue)


def read_env(family, env):
    return balance.read(env) if family == "inverted_pendulum" else env.state[cartpole.ORDER].copy()


def restore(family, env, state):
    if family == "inverted_pendulum":
        balance.load(env, state)
    else:
        env.state = state[cartpole.ORDER].copy()
        env.steps_beyond_terminated = None


def advance(family, env, action):
    if family == "inverted_pendulum":
        return balance.simulate(env, np.array([action]))
    env.steps_beyond_terminated = None
    env.step(int(action >= 0))
    return read_env(family, env)


def start(family, rng, n):
    q = balance.start_states(n, rng) if family == "inverted_pendulum" else cartpole.initial(n, rng)
    # The prefix is provided before evaluation starts. Keep candidate initial pole
    # angles closer to upright to leave space for input excitation.
    q[:, 1] *= 0.45
    q[:, 2:] *= 0.72
    return q


def actions(family, rng, shape):
    if family == "inverted_pendulum":
        return rng.uniform(-1, 1, shape)
    return 2 * rng.integers(0, 2, shape) - 1


def failed(family, q):
    invalid = ~np.isfinite(q).all(axis=-1)
    if family == "inverted_pendulum":
        return invalid | (np.abs(q[..., 1]) > 0.20)
    return invalid | (np.abs(q[..., 1]) > cartpole.ANGLE) | (np.abs(q[..., 0]) > cartpole.POSITION)


def collect(family, horizon, count, branches, cue, seed, eye, device, *, mode="visual", absorbing=False):
    rng = np.random.default_rng(seed)
    initial = start(family, rng, count)
    past = actions(family, rng, (count, HISTORY))
    controls = actions(family, rng, (count, branches, horizon))
    previous = np.empty((count, HISTORY + 1, 4), dtype=np.float32)
    raw = np.empty((count, branches, horizon, 4), dtype=np.float32)
    env = make_env(family, cue)
    try:
        for i, q in enumerate(initial):
            for _ in range(256 if absorbing else 1):
                restore(family, env, q)
                previous[i, 0] = q
                for j, action in enumerate(past[i], start=1):
                    previous[i, j] = advance(family, env, action)
                if not absorbing or not failed(family, previous[i]).any():
                    break
                q = start(family, rng, 1)[0]
                past[i] = actions(family, rng, (HISTORY,))
            else:
                raise RuntimeError("Unable to collect a nonterminated visual prefix")
            # The evaluator draws from the same reset distribution. No future is
            # included in the descriptor. Branches share the same prefix.
            branch_start = read_env(family, env)
            for k, sequence in enumerate(controls[i]):
                restore(family, env, branch_start)
                stopped = False
                observed = branch_start
                for j, action in enumerate(sequence):
                    if not stopped:
                        observed = advance(family, env, action)
                        stopped = absorbing and bool(failed(family, observed))
                    raw[i, k, j] = observed
    finally:
        env.close()
    hist = encode(previous, eye, family, device, mode)
    z_future = encode(raw, eye, family, device, mode)
    all_p = torch.cat((hist[:, None, -2:].expand(-1, branches, -1, -1), z_future), dim=2)
    state = features(all_p)
    a = torch.as_tensor(controls, device=device, dtype=torch.float32)[..., None]
    a = torch.cat((a, torch.zeros_like(a)), -1)
    pre = torch.as_tensor(past, device=device, dtype=torch.float32)[..., None]
    g = torch.zeros((count, 2), device=device)
    return state, a, hist, pre, g, np.asarray(previous)


def materialize(batch, strategy, hint=None):
    state, actions_, hist, pre, goal, _ = batch
    selected_context = context(hist, pre, strategy, hint)
    return state, actions_, selected_context[:, None].expand(-1, actions_.shape[1], -1), goal


def render_report():
    return {"image_shape": [3, SIZE, SIZE], "history_steps": HISTORY, "device": "cuda"}
