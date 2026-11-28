"""Guard conditional visual decisions during updates to hidden dynamics."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import jacfwd

import balance
from protection import project
from run import write_json
import visual_active_probe as ap
import visual_data as vd
import visual_pilot as vp
from visual_action_gap import starts


SEEDS = (1103, 1109, 1117, 1123, 1129, 1151, 1153, 1163)
SHIFTS = ((0.30, 1.20), (0.81, 1.66), (0.82, 1.18))
METHODS = ("ft", "er", "scale", "common", "conditional")
READOUT_NOISE = 0.015
TAU = 0.02
OLD_TOLERANCE = 0.0015


def samples(seed, eye, gain_pair, count):
    x, y, usable, response = ap.training_data(seed, eye, "cpu", gain_pair, count)
    group = response >= response.median()
    return [(x[(group == label)[:, None] & usable], y[(group == label)[:, None] & usable])
            for label in (False, True)]


def ridge(batches, memory=None):
    rows = []
    for i, (x, y) in enumerate(batches):
        normal, target = x.T @ x, x.T @ y
        if memory is not None:
            old_x, old_y = memory[i]
            normal = normal + old_x.T @ old_x
            target = target + old_x.T @ old_y
        rows.append(torch.linalg.solve(normal + .02 * torch.eye(x.shape[-1]), target))
    return torch.stack(rows)


def loss(coeff, data):
    return torch.stack([(x @ w - y).square().mean() for (x, y), w in zip(data, coeff)]).mean()


def anchors(eye, seed):
    rng = np.random.default_rng(seed)
    env = balance.create()
    try:
        physical = []
        for q in starts(env, rng):
            balance.load(env, q)
            frames = np.stack((q, balance.simulate(env, np.zeros(1))))
            if not vd.failed("inverted_pendulum", frames).any():
                physical.append(frames)
            if len(physical) == 12:
                break
    finally:
        env.close()
    pose = vd.encode(np.stack(physical), eye, "inverted_pendulum", "cpu")[..., 1]
    pose += pose.new_tensor(rng.normal(0, READOUT_NOISE, pose.shape))
    return pose, torch.zeros(len(pose)), ap.action_bank(pose, rng, ap.HORIZON, 9, 37)[1]


def old_risks(coeff, reference, queries, noise, conditional):
    pose, previous, actions = queries
    history, obs_old = reference
    predicted, obs = ap.rollout_table(coeff, pose, previous, actions)
    if conditional:
        prior = pose.new_full((len(pose), 2), 0.5)
        prefix_cost = ap.posterior_cost(predicted, obs, prior, noise)
        nodes = pose.new_tensor((-3 ** 0.5, 0, 3 ** 0.5))
        weights = pose.new_tensor((1 / 12, 1 / 3, 1 / 12) * 2)
        imagined = (obs_old[..., None] + noise[:, None] * nodes).flatten(-2)
        ll = -0.5 * ((imagined[..., None] - obs[:, :, None]) / noise).square() - noise.log()
        posterior = ll.softmax(-1)
        suffix = (-torch.einsum("bpsm,bpqm->bpqs", predicted, posterior) / TAU).softmax(-1)
        reference_world = history.transpose(-1, -2).repeat_interleave(len(nodes), dim=-2)
        future = ((suffix * reference_world).sum(-1) * weights).sum(-1)
    else:
        current = predicted.mean(-1)
        prefix_cost = current.min(-1).values
        suffix = (-current / TAU).softmax(-1)
        future = (suffix * history.mean(-1)).sum(-1)
    return ((-prefix_cost / TAU).softmax(-1) * future).sum(-1)


def guarded(coef, direction, cal, queries, noise, conditional):
    reference = ap.rollout_table(coef, *queries)

    def risk_at(w):
        return old_risks(w.reshape_as(coef), reference, queries, noise, conditional)

    risks = jacfwd(risk_at)(coef.flatten())
    step = direction.flatten()
    active = (risks @ step).topk(6).indices
    f = (coef + direction).detach().requires_grad_()
    after = loss(f, cal)
    grad = torch.autograd.grad(after, f)[0].flatten()
    room = .05 * (loss(coef, cal) - after.detach()).clamp_min(0)
    floor = torch.cat((coef.new_full((len(active),), -OLD_TOLERANCE), (-grad @ step - room)[None]))
    constrained, residual = project(step, -torch.cat((risks[active], grad[None]), dim=0), floor)
    return constrained.reshape_as(coef), residual


def trial(eye, seed):
    warm, noise = ap.fit(eye, "cpu", seed)
    queries = anchors(eye, 17489 * seed + 17)
    stock = samples(6199 * seed + 61, eye, ap.GAINS, 256)
    replay = [(x[:256], y[:256]) for x, y in stock]
    old = samples(6199 * seed + 103, eye, ap.GAINS, 256)
    phase = []
    for i, pair in enumerate(SHIFTS):
        base = seed * 67003 + 263 * i
        phase.append([samples(base + offset, eye, pair, count)
                      for offset, count in ((11, 256), (71, 128), (113, 256))])
    anchor_noise = (noise.square() + 6 * READOUT_NOISE ** 2).sqrt()
    score_seed = 6011 * seed + 107
    start = ap.evaluate(eye, "cpu", score_seed, warm, noise, "posterior", READOUT_NOISE)
    records = {"nominal": start}
    for method in METHODS:
        clock = time.perf_counter()
        weights = warm
        rows = []
        for train, cal, test in phase:
            goal = ridge(train, replay if method == "er" else None)
            direction = 0.65 * (goal - weights)
            residue = 0.0
            if method in ("scale", "common", "conditional"):
                protected, residue = guarded(weights, direction, cal, queries, anchor_noise, method != "common")
                if method == "scale":
                    match = loss(weights + protected, cal)
                    fraction = min(np.linspace(0, 1, 41), key=lambda f: abs(loss(weights + f * direction, cal) - match))
                    direction = fraction * direction
                else:
                    direction = protected
            weights = weights + direction
            rows.append({"new_mse": loss(weights, test).item(), "old_mse": loss(weights, old).item(),
                         "projection_residual": residue, "step_norm": direction.norm().item()})
        outcome = ap.evaluate(eye, "cpu", score_seed, weights, noise, "posterior", READOUT_NOISE)
        records[method] = {**outcome, "stages": rows, "mean_new_mse": float(np.mean([r["new_mse"] for r in rows])),
                           "mean_old_mse": float(np.mean([r["old_mse"] for r in rows])),
                           "seconds": time.perf_counter() - clock}
    size = lambda tensors: sum(t.numel() * t.element_size() for t in tensors)
    return {"methods": records, "memory": {"replay_bytes": size([x for pair in replay for x in pair]),
                                            "anchor_bytes": size(queries[:2])}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eye", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("runs/V12-visual-adapt-probe")
    root.mkdir(parents=True, exist_ok=False)
    files = ("visual_adapt_probe.py", "visual_active_probe.py", "visual_action_gap.py", "visual_identification.py",
             "visual_data.py", "visual_pilot.py", "balance.py", "cartpole.py", "run.py", "propagation.py",
             "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/visual_adapt_probe.md")
    eye = vd.Eye()
    eye.load_state_dict(torch.load(args.eye, weights_only=True, map_location="cpu"))
    eye.requires_grad_(False).eval()
    for seed in SEEDS:
        folder = root / str(seed)
        folder.mkdir()
        write_json(folder / "config.json", {"seed": seed, "shifts": SHIFTS, "noise_rad": READOUT_NOISE,
                                           "eye": str(args.eye), "methods": METHODS, "tau": TAU,
                                           "old_risk_tolerance": OLD_TOLERANCE})
        meta = vp.metadata(hashes, "cpu")
        write_json(folder / "metadata.json", meta)
        start = time.perf_counter()
        try:
            result = trial(eye, seed)
            write_json(folder / "metrics.json", {**result, "seconds": time.perf_counter() - start})
            meta["status"] = "ok"
            print(seed, {m: (d["failure"], d.get("mean_new_mse")) for m, d in result["methods"].items()},
                  round(time.perf_counter() - start, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(folder / "metadata.json", meta)


if __name__ == "__main__":
    main()
