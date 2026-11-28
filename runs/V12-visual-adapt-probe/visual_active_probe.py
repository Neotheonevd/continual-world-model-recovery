"""Fit unlabeled visual dynamics modes and test information-aware receding control."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

import balance
from run import write_json
import visual_data as vd
import visual_pilot as vp
from visual_action_gap import candidates, starts
from visual_identification import GAINS


SEEDS = (1009, 1013, 1019, 1021, 1031, 1033)
NOISE_SEEDS = (1061, 1063, 1069, 1087, 1091, 1093)
HORIZON = 12
TRIALS = 64
MODES = ("expected", "robust", "recourse", "oracle")
NOISE_LEVELS = (0.0, 0.015)


def regressors(last, older, action, previous):
    return torch.stack((last, last - older, action, previous, torch.ones_like(last)), dim=-1)


def training_data(seed, eye, device, gain_pair=GAINS, count=1024):
    rng = np.random.default_rng(seed)
    initial = vd.start("inverted_pendulum", rng, count)
    action = rng.uniform(-1, 1, (len(initial), 14))
    gains = rng.permutation(np.repeat(gain_pair, len(initial) // 2))
    trace = np.zeros((len(initial), action.shape[1] + 1, 4))
    env = balance.create()
    try:
        for i, (sample, gain, controls) in enumerate(zip(initial, gains, action)):
            env.model.actuator_gear[:, 0] = 100 * gain
            balance.load(env, sample)
            trace[i, 0] = sample
            for j, a in enumerate(controls, start=1):
                trace[i, j] = balance.simulate(env, np.array([a]))
    finally:
        env.close()
    obs = vd.encode(trace, eye, "inverted_pendulum", device)
    actions = torch.as_tensor(action, device=device, dtype=torch.float32)
    response = vd.context(obs[:, :7], actions[:, :6, None], "response")[:, -1]
    theta = obs[..., 1]
    older, last, next_ = theta[:, :-2], theta[:, 1:-1], theta[:, 2:]
    x = regressors(last, older, actions[:, 1:], actions[:, :-1])
    y = next_ - 2 * last + older
    usable = (older.abs() < 0.30) & (last.abs() < 0.30) & (next_.abs() < 0.30)
    return x, y, usable, response


def fit(eye, device, seed):
    x, y, usable, response = training_data(13009 * seed + 41, eye, device)
    center = response.median()
    group = response >= center
    held_x, held_y, held, held_response = training_data(8011 * seed + 23, eye, device)
    held_group = held_response >= center
    coefficients, errors = [], []
    for label in (False, True):
        keep = (group == label)[:, None] & usable
        x0, y0 = x[keep].double(), y[keep].double()
        w = torch.linalg.solve(x0.T @ x0 + 0.02 * torch.eye(5, device=device), x0.T @ y0).float()
        coefficients.append(w)
        observed = (held_group == label)[:, None] & held
        error = (held_x[observed] @ w - held_y[observed]).square().mean().sqrt()
        errors.append(error.clamp_min(0.002))
    return torch.stack(coefficients), torch.stack(errors)


def predict(old, latest, previous, action, coefficients):
    offset = coefficients[0] * latest + coefficients[1] * (latest - old)
    offset = offset + coefficients[2] * action + coefficients[3] * previous + coefficients[4]
    return 2 * latest - old + offset


def posterior_cost(score, observed, probability, noise):
    # A three-node Gaussian quadrature for each candidate latent mode.
    roots = score.new_tensor((-3 ** 0.5, 0, 3 ** 0.5))
    weights = score.new_tensor((1 / 6, 2 / 3, 1 / 6))
    hypothetical = (observed[..., None] + noise[:, None] * roots).flatten(-2)
    likelihood = -0.5 * ((hypothetical[..., None] - observed[:, :, None]) / noise).square() - noise.log()
    belief = (likelihood + probability[:, None, None].clamp_min(1e-10).log()).softmax(dim=-1)
    costs = torch.einsum("bpsm,bpqm->bpqs", score, belief).min(dim=-1).values
    mass = (probability[..., None] * weights).flatten(-2)
    return (costs * mass[:, None]).sum(dim=-1)


def action_bank(pose, rng, horizon, prefixes=17, suffix_count=65):
    sample = candidates(rng)[:suffix_count, :, 0]
    shared = min(2, horizon)
    level = torch.linspace(-1, 1, prefixes, device=pose.device)
    suffix = pose.new_tensor(sample[:, :horizon - shared])
    published = level[:, None, None].expand(-1, len(suffix), shared)
    commands = torch.cat((published, suffix[None].expand(len(level), -1, -1)), dim=-1)
    return level, commands


def rollout_table(coefficients, pose, prior, commands):
    old = pose[:, 0, None, None, None]
    now = pose[:, 1, None, None, None]
    last_a = prior[:, None, None, None]
    peak = now.abs()
    weights = coefficients.T[:, None, None, :]
    for j in range(commands.shape[-1]):
        action = commands[..., j, None]
        next_ = predict(old, now, last_a, action, weights)
        peak = torch.maximum(peak, next_.abs())
        if j + 1 == min(2, commands.shape[-1]):
            observed = next_[:, :, 0]
        old, now, last_a = now, next_, action
    return peak + 0.05 * now.abs(), observed


def plans(coefficients, noise, pose, prior, posterior, rng, horizon, mode):
    level, commands = action_bank(pose, rng, horizon)
    score, observed = rollout_table(coefficients, pose, prior, commands)
    if mode == "expected":
        best = (score * posterior[:, None, None]).sum(-1).min(dim=2).values
    elif mode == "posterior":
        best = posterior_cost(score, observed, posterior, noise)
    else:
        active = posterior[:, None, None] > 0.05
        score = score.masked_fill(~active, -torch.inf)
        best = score.max(dim=-1).values.min(dim=2).values
        if mode in ("recourse", "optimistic") and horizon > 2:
            conditional = score.min(dim=2).values.max(dim=-1).values
            separable = (observed[..., 0] - observed[..., 1]).abs() > 3 * noise.max()
            best = conditional if mode == "optimistic" else torch.where(separable, conditional, best)
    return level[best.argmin(dim=1)]


def evaluate(eye, device, seed, coefficients, noise, mode, readout_noise=0):
    rng = np.random.default_rng(seed)
    anchor = balance.create()
    try:
        starts_ = starts(anchor, rng)[:TRIALS]
    finally:
        anchor.close()
    envs, poses = [], []
    for factor in GAINS:
        for initial in starts_:
            env = balance.create()
            env.model.actuator_gear[:, 0] = 100 * factor
            balance.load(env, initial)
            # Invert nothing. Record an additional identical zero-action frame.
            after = balance.simulate(env, np.zeros(1))
            envs.append(env)
            poses.append([initial, after])
    n = len(envs)
    pose_raw = np.asarray(poses)
    healthy = ~vd.failed("inverted_pendulum", pose_raw).any(axis=-1)
    failed = ~healthy
    pose = vd.encode(pose_raw, eye, "inverted_pendulum", device)[..., 1]
    observation_error = np.random.default_rng(seed + 883).normal(0, readout_noise, (HORIZON + 2, n))
    pose += pose.new_tensor(observation_error[:2].T)
    noise = (noise.square() + 6 * readout_noise ** 2).sqrt()
    prior = pose.new_zeros(n)
    posterior_logits = pose.new_zeros((n, 2))
    mode_for_gain = coefficients[:, 2:4].sum(-1).abs().argsort()
    true_mode = mode_for_gain[torch.arange(2, device=device).repeat_interleave(TRIALS)]
    if mode == "oracle":
        posterior_logits.scatter_(1, true_mode[:, None], 12.)
    accuracy = []
    elapsed = time.perf_counter()
    try:
        for step in range(HORIZON):
            probability = posterior_logits.softmax(dim=-1)
            action = plans(coefficients, noise, pose, prior, probability, rng, HORIZON - step, mode)
            predict_next = predict(pose[:, :1], pose[:, 1:], prior[:, None], action[:, None], coefficients.T)
            cmd = action.cpu().numpy()
            for i, (env, a) in enumerate(zip(envs, cmd)):
                if not failed[i]:
                    pose_raw[i, 1] = balance.simulate(env, np.array([a]))
            failed |= vd.failed("inverted_pendulum", pose_raw[:, 1])
            seen = vd.encode(pose_raw[:, 1], eye, "inverted_pendulum", device)[:, 1]
            seen += seen.new_tensor(observation_error[step + 2])
            if mode != "oracle":
                likelihood = -0.5 * ((seen[:, None] - predict_next) / noise).square() - noise.log()
                posterior_logits += likelihood
                posterior_logits = (posterior_logits - posterior_logits.max(dim=-1, keepdim=True).values).clamp_min(-8)
            accuracy.append(float((posterior_logits.argmax(dim=-1) == true_mode).float().mean()))
            pose, prior = torch.stack((pose[:, 1], seen), dim=-1), action
    finally:
        for env in envs:
            env.close()
    return {"failure": float(failed[healthy].mean()), "eligible": int(healthy.sum()),
            "accuracy_by_step": accuracy, "seconds": time.perf_counter() - elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--eye", type=Path, required=True)
    parser.add_argument("--noise-study", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    eye = vd.Eye().to(args.device)
    eye.load_state_dict(torch.load(args.eye, weights_only=True, map_location=args.device))
    eye.requires_grad_(False).eval()
    tag = "V11-visual-probe-noise" if args.noise_study else "V10-visual-active-probe"
    plan = "visual_probe_noise.md" if args.noise_study else "visual_active_probe.md"
    seeds = NOISE_SEEDS if args.noise_study else SEEDS
    levels = NOISE_LEVELS if args.noise_study else (0.0,)
    modes = (*MODES, "optimistic", "posterior") if args.noise_study else MODES
    root = Path("runs") / tag
    root.mkdir(parents=True, exist_ok=False)
    files = ("visual_active_probe.py", "visual_action_gap.py", "visual_identification.py", "visual_data.py",
             "visual_pilot.py", "balance.py", "cartpole.py", "run.py", "propagation.py", "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/" + plan)
    for seed in seeds:
        part = root / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "gains": GAINS, "horizon": HORIZON, "trials": TRIALS,
                                         "modes": modes, "eye": str(args.eye), "device": args.device,
                                         "readout_noise_rad": levels})
        meta = vp.metadata(hashes, args.device)
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        try:
            coeff, noise = fit(eye, args.device, seed)
            results = {str(s): {m: evaluate(eye, args.device, 48109 * seed + 151, coeff, noise, m, s)
                                for m in modes} for s in levels}
            record = {"levels": results} if args.noise_study else {"methods": results["0.0"]}
            write_json(part / "metrics.json", {**record, "coefficients": coeff.tolist(),
                                              "noise": noise.tolist(), "seconds": time.perf_counter() - started})
            meta["status"] = "ok"
            print(seed, {s: {m: r["failure"] for m, r in result.items()} for s, result in results.items()},
                  round(time.perf_counter() - started, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
