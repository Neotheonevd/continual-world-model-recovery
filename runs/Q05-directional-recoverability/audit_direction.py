"""Predict harmful first-action switches before a frozen-bank world-model update."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import functional_call, jvp

import audit_reachability as reach
import audit_recovery as ar
import balance
import cartpole
from protection import flatten, unpack
from run import write_json
import visual_data as vd
import visual_pilot as vp


SEEDS = (1451, 1453, 1459, 1471, 1481, 1483, 1487, 1489)
SCALES = (0.25, 0.5, 1.0)
NAME = "cartpole"


def site_scores(net, template, vector, state, controls, context, *, independent=False):
    current = state
    history = []
    for idx in range(controls.shape[-2]):
        origin = current.detach() if independent else current
        current = functional_call(net, unpack(vector, template), (origin, controls[:, :, idx], context))
        history.append(current)
    return vp.path_cost(NAME, torch.stack(history, dim=-2))


def class_costs(value, good):
    return value.masked_fill(~good, torch.inf).min(-1).values, value.masked_fill(good, torch.inf).min(-1).values


def gap(value, good):
    yes, no = class_costs(value, good)
    return no - yes


def probe_snapshot(ports, net, params, eye, device, snap, seed):
    _time, _policy, hist, past, context_ids = snap
    state, _ = hist[:, -1], past[:, -1]
    attainable = np.zeros((len(hist), 2), dtype=bool)
    for idx, env in enumerate(ports):
        selected = context_ids == idx
        if selected.any():
            attainable[selected] = reach.enumerate_first(env, state[selected])
    partly_viable = attainable.sum(-1) == 1
    if not partly_viable.any():
        return len(hist), {}
    hist, past, attainable = hist[partly_viable], past[partly_viable], attainable[partly_viable]
    n = len(hist)
    z = vd.encode(hist, eye, NAME, device)
    actuations = torch.as_tensor(past[..., None], dtype=torch.float32, device=device)
    obs, ctx = vd.features(z)[:, -1], vd.context(z, actuations, "history")
    costs = lambda p: vp.path_cost(NAME, p)
    bank, _ = balance.plan(net, params[0], obs, ctx, None, ar.CFG, costs, discrete=True,
                           draws=reach.draws(torch.Generator().manual_seed(seed), n, device), return_pool=True)
    exists = torch.as_tensor(attainable, device=device)
    good = exists.gather(1, (bank[..., 0, 0] > 0).long())
    base = flatten(params[0]).detach()
    direction = flatten(params[1]).detach() - base
    frames = obs[:, None].expand(-1, bank.shape[1], -1)
    control_info = ctx[:, None].expand(-1, bank.shape[1], -1)

    def costs_at(x, *, independent=False):
        return site_scores(net, params[0], x, frames, bank, control_info, independent=independent)

    with torch.no_grad():
        values, derivative = jvp(costs_at, (base,), (direction,))
        _, frozen_derivative = jvp(lambda x: costs_at(x, independent=True), (base,), (direction,))
        margin = gap(values, good)
        mask = torch.isfinite(margin) & (margin > 1e-6)
        if not mask.any():
            return len(state), {}
        left = values.masked_fill(~good, torch.inf).argmin(-1, keepdim=True)
        right = values.masked_fill(good, torch.inf).argmin(-1, keepdim=True)
        frozen_winners = (derivative.gather(-1, right) - derivative.gather(-1, left))[:, 0]
        x0 = functional_call(net, params[0], (frames, bank[:, :, 0], control_info))
        by_scale = {}
        for fraction in SCALES:
            future = costs_at(base + direction * fraction)
            estimate = gap(values + fraction * derivative, good)
            x1 = functional_call(net, unpack(base + fraction * direction, params[0]),
                                 (frames, bank[:, :, 0], control_info))
            data = {"harm": (gap(future, good) < 0).to(values), "tangent": -estimate,
                    "old_winners": -(margin + fraction * frozen_winners),
                    "direct_only": -gap(values + fraction * frozen_derivative, good),
                    "margin": -margin, "local_mse": (x1 - x0).square().mean(dim=(-1, -2))}
            by_scale[str(fraction)] = {k: v[mask].cpu().tolist() for k, v in data.items()}
    return len(state), by_scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eye", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    eye = vd.Eye().to(args.device)
    eye.load_state_dict(torch.load(args.eye, weights_only=True, map_location=args.device))
    eye.requires_grad_(False).eval()
    root = Path("runs/Q05-directional-recoverability")
    root.mkdir(parents=True, exist_ok=False)
    files = ("audit_direction.py", "audit_reachability.py", "audit_recovery.py", "visual_pilot.py",
             "visual_data.py", "visual_continual.py", "balance.py", "cartpole.py", "continual.py", "run.py",
             "propagation.py", "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/audit_direction.md")
    for seed in SEEDS:
        part = root / str(seed)
        part.mkdir()
        config = {"seed": seed, "family": NAME, "horizon": reach.HORIZON, "scales": SCALES, "planning": ar.CFG}
        write_json(part / "config.json", config)
        meta = vp.metadata(hashes, args.device)
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        ports = [cartpole.create(cue) for cue in ar.OLD]
        try:
            equation_error = reach.verify(ports, seed)
            model, old, update, _ = ar.train(NAME, seed, eye, args.device)
            params = (old, update["ft"])
            snapshots = reach.get_snapshots(ports, model, params, eye, args.device, seed * 90023 + 97)
            data = [probe_snapshot(ports, model, params, eye, args.device, row, seed * 6811 + i * 29)
                    for i, row in enumerate(snapshots)]
            elapsed = time.perf_counter() - started
            combined = {}
            for _, measures in data:
                for level, rows in measures.items():
                    target = combined.setdefault(level, {key: [] for key in rows})
                    for key, observations in rows.items():
                        target[key].extend(observations)
            write_json(part / "metrics.json", {"queries": sum(n for n, _ in data), "scores": combined,
                                              "finite_difference_match": equation_error, "seconds": elapsed})
            meta["status"] = "ok"
            print(seed, {key: (len(row["harm"]), int(sum(row["harm"]))) for key, row in combined.items()},
                  round(elapsed, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            for env in ports:
                env.close()
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
