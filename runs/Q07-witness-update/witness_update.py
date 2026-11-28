"""Repair a visual dynamics update using a small archive of certified continuations."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import functional_call, jacrev

import audit_bounds as ab
import audit_direction as ad
import audit_irreversibility as ai
import audit_reachability as reach
import audit_recovery as ar
import balance
import cartpole
from propagation import batch_data
from protection import flatten, project, unpack
from run import write_json
import visual_data as vd
import visual_pilot as vp


NAME = "cartpole"
SEEDS = (1709, 1721, 1733, 1741, 1747, 1753, 1759, 1777)
SHORT_HORIZON = 8
CONSTRAINTS = 16
TOLERANCE = .03


def observations(eye, history, prior, device):
    z = vd.encode(history, eye, NAME, device)
    command = torch.as_tensor(prior[..., None], device=device, dtype=torch.float32)
    return vd.features(z)[:, -1], vd.context(z, command, "history")


def features_from_simulation(ports, seed, count):
    rng = np.random.default_rng(seed)
    history, prior, contexts = [], [], []
    for i, env in enumerate(ports):
        raw = vd.start(NAME, rng, count * 3)
        actions = vd.actions(NAME, rng, (len(raw), vd.HISTORY))
        frames = [raw]
        for u in actions.T:
            frames.append(reach.advance(env, frames[-1], u))
        stack = np.stack(frames, axis=1)
        viable = np.flatnonzero(~vd.failed(NAME, stack).any(axis=1))[:count]
        history.append(stack[viable])
        prior.append(actions[viable])
        contexts.append(np.full(len(viable), i))
    return tuple(np.concatenate(items) for items in (history, prior, contexts))


def scores(model, params, obs, context, bank):
    visits = balance.path(model, params, obs[:, None].expand(-1, bank.shape[1], -1), bank,
                          context[:, None].expand(-1, bank.shape[1], -1))
    return vp.path_cost(NAME, visits)


@torch.no_grad()
def archive(ports, eye, model, old, ft, seed, device):
    history, prior, regions = features_from_simulation(ports, seed, 560)
    stored = {"certified": [], "proxy": []}
    parsed = {"queries": len(history), "past_success": 0}
    rng = torch.Generator().manual_seed(seed + 519)
    for low in range(0, len(history), 96):
        span = slice(low, low + 96)
        states, cues = history[span, -1], regions[span]
        obs, context = observations(eye, history[span], prior[span], device)
        bank, preferred = balance.plan(model, old, obs, context, None, ar.CFG, lambda p: vp.path_cost(NAME, p),
                                       discrete=True, draws=reach.draws(rng, len(obs), device), return_pool=True)
        selected_sign = bank[torch.arange(len(obs), device=device), preferred, 0, 0] > 0
        alternate = bank.clone()
        alternate[:, :, 0, 0] *= -1
        bank = torch.cat((bank, alternate), dim=1)
        physical = ab.pool_witnesses(ports, cues, states, bank[..., 0].cpu().numpy())
        ceiling = ai.feasible(ports, cues, states, np.ones(len(states), dtype=bool), SHORT_HORIZON)
        if (physical & ~ceiling).any():
            raise AssertionError("A genuine witness cannot contradict the short-horizon necessary condition")
        witnessed = torch.as_tensor(physical, device=device)
        possible = torch.as_tensor(ceiling, device=device)
        eligible = witnessed.gather(1, selected_sign[:, None].long())[:, 0] & (witnessed.sum(1) == 1)
        parsed["past_success"] += int(eligible.sum())
        if not eligible.any():
            continue
        allowed = (bank[..., 0, 0] > 0) == selected_sign[:, None]
        before = scores(model, old, obs, context, bank)
        current = scores(model, ft, obs, context, bank)
        old_gap = before.masked_fill(allowed, torch.inf).min(1).values - before.masked_fill(~allowed, torch.inf).min(1).values
        gap = current.masked_fill(allowed, torch.inf).min(1).values - current.masked_fill(~allowed, torch.inf).min(1).values
        rows = torch.arange(len(obs), device=device)
        preferred = current.masked_fill(~allowed, torch.inf).argmin(1)
        other = current.masked_fill(allowed, torch.inf).argmin(1)
        pairs = bank[rows[:, None], torch.stack((preferred, other), 1)]
        certificate = ~possible.gather(1, (~selected_sign)[:, None].long())[:, 0]
        for name, filter_ in (("certified", certificate), ("proxy", torch.ones_like(certificate))):
            mask = eligible & filter_ & (old_gap > 0)
            if mask.any():
                stored[name].append((obs[mask], context[mask], pairs[mask], old_gap[mask], gap[mask]))
    collection = {name: tuple(torch.cat(l) for l in zip(*rows)) for name, rows in stored.items()}
    return collection, parsed


def mse_through(model, template, vector, data):
    current = unpack(vector, template)
    return torch.stack([(functional_call(model, current, (x, a, c)) - y).square().mean()
                        for x, a, c, y in data]).mean()


def calibrate(model, old, ft, pool, calibration):
    anchor = flatten(old).detach()
    proposed = flatten(ft).detach()
    base_loss = float(mse_through(model, ft, proposed, calibration))
    repair = {"anchors": 0, "constrained": 0, "active_before": 0, "active_after": 0,
              "calibration_mse": base_loss, "relative_repair": 0.0, "threshold": base_loss * (1 + TOLERANCE)}
    if not pool:
        return proposed, repair
    obs, ctx, pairs, previous, predicted = pool
    if not len(obs):
        return proposed, repair
    choose = predicted.argsort()[:CONSTRAINTS]
    obs, ctx, pairs, previous = obs[choose], ctx[choose], pairs[choose], previous[choose]
    limit = .18 * previous

    def margins(vector):
        result = scores(model, unpack(vector, ft), obs, ctx, pairs)
        return result[:, 1] - result[:, 0]

    before = margins(proposed)
    repair.update(anchors=len(pool[0]), constrained=len(choose), active_before=int((before < limit).sum()),
                  active_after=int((before < limit).sum()))
    if not repair["active_before"]:
        return proposed, repair
    rows = jacrev(margins)(proposed)
    loss_grad = jacrev(lambda x: mse_through(model, ft, x, calibration))(proposed)
    rhs = torch.cat((limit - before, proposed.new_tensor([-TOLERANCE * base_loss])))
    delta, violation = project(torch.zeros_like(proposed), torch.cat((rows, -loss_grad[None])), rhs)
    radius = max(1e-9, float(torch.linalg.vector_norm(proposed - anchor)))
    delta = delta * min(1., .75 * radius / max(1e-9, float(torch.linalg.vector_norm(delta))))
    score = (repair["active_before"], float(torch.relu(limit - before).sum()))
    chosen = proposed
    with torch.no_grad():
        for scale in (.25, .5, .75, 1.):
            candidate = proposed + scale * delta
            error = float(mse_through(model, ft, candidate, calibration))
            gap = margins(candidate)
            loss = (int((gap < limit).sum()), float(torch.relu(limit - gap).sum()))
            if error <= repair["threshold"] and loss < score:
                chosen, score = candidate, loss
                repair.update(calibration_mse=error, active_after=loss[0],
                              relative_repair=scale * float(torch.linalg.vector_norm(delta)) / radius)
    repair["linear_residual"] = violation
    return chosen, repair


def matched_shrink(model, old, ft, target, calibration):
    start, update = flatten(old).detach(), flatten(ft).detach()
    for ratio in np.linspace(0., 1., 26):
        with torch.no_grad():
            candidate = torch.lerp(start, update, float(ratio))
            value = float(mse_through(model, ft, candidate, calibration))
        if value <= target * (1 + TOLERANCE):
            return candidate, float(ratio), value
    return update, 1., float(mse_through(model, ft, update, calibration))


@torch.no_grad()
def evaluate(ports, net, parameters, eye, device, seed):
    evaluated = {m: {"harm": 0, "rescue": 0, "wrong": 0} for m in parameters}
    eligible = 0
    for index, row in enumerate(ad.random_viable_frontier(ports, seed)):
        _, _, history, past, cues = row
        labels = ai.feasible(ports, cues, history[:, -1], np.ones(len(history), dtype=bool), reach.HORIZON)
        obs, ctx = observations(eye, history, past, device)
        draws = reach.draws(torch.Generator().manual_seed(seed + 8143 * index), len(history), device)
        outcomes = {}
        for name, params in parameters.items():
            action = balance.plan(net, params, obs, ctx, None, ar.CFG, lambda p: vp.path_cost(NAME, p),
                                  discrete=True, draws=draws)[:, 0].cpu().numpy()
            outcomes[name] = labels[np.arange(len(labels)), (action > 0).astype(int)]
        initial = outcomes["old"]
        eligible += len(initial)
        for name, path in outcomes.items():
            evaluated[name]["harm"] += int((initial & ~path).sum())
            evaluated[name]["rescue"] += int((~initial & path).sum())
            evaluated[name]["wrong"] += int((~path).sum())
    return {"queries": eligible, "counts": evaluated}


def trial(eye, device, seed):
    ports = [cartpole.create(cue) for cue in ar.OLD]
    try:
        simulator_error = reach.verify(ports, seed)
        model, old, updated, errors = ar.train(NAME, seed, eye, device, extra_methods=("mir",))
        ft = updated["ft"]
        raw = [vd.materialize(vd.collect(NAME, ar.CFG["horizon"], 128, 1, cue, seed * 69061 + 107 * i,
                                         eye, device), "history") for i, cue in enumerate(ar.DRIFT[2:])]
        cal = [batch_data(x, 0, len(x[0])) for x in raw]
        stock, coverage = archive(ports, eye, model, old, ft, seed * 69061 + 17, device)
        controls = {"old": old, "ft": ft, "er": updated["er"], "mir": updated["mir"]}
        repairs = {}
        for mode in ("certified", "proxy"):
            repaired, repairs[mode] = calibrate(model, old, ft, stock[mode], cal)
            controls[mode] = unpack(repaired, ft)
        adapted, scale, error = matched_shrink(model, old, ft, repairs["certified"]["calibration_mse"], cal)
        controls["shrink"] = unpack(adapted, ft)
        frontier = evaluate(ports, model, controls, eye, device, seed * 69061 + 9721)
        hold = [vd.materialize(vd.collect(NAME, ar.CFG["horizon"], 128, 1, cue, seed * 69061 + 4919 + 331 * i,
                                          eye, device), "history") for i, cue in enumerate(ar.DRIFT)]
        fit = {m: {"old": float(np.mean([vp.regression_mse(model, p, data) for data in hold[:2]])),
                   "new": float(np.mean([vp.regression_mse(model, p, data) for data in hold[2:]]))} for m, p in controls.items()}
        closed = {m: vp.control(model, p, eye, NAME, ar.OLD, seed * 71113, "history", device, ar.CFG)
                  for m, p in controls.items()}
        return {"frontier": frontier, "closed": closed, "held_mse": fit, "initial_hold": errors,
                "repair": repairs, "archive_coverage": coverage, "shrink_ratio": scale, "shrink_calibration_mse": error,
                "simulator_error": simulator_error}
    finally:
        for env in ports:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eye", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--name", default="Q07-witness-update")
    args = parser.parse_args()
    torch.set_num_threads(2)
    eye = vd.Eye().to(args.device)
    eye.load_state_dict(torch.load(args.eye, weights_only=True, map_location=args.device))
    eye.requires_grad_(False).eval()
    root = Path("runs") / args.name
    root.mkdir(parents=True, exist_ok=False)
    files = ("witness_update.py", "audit_bounds.py", "audit_direction.py", "audit_irreversibility.py", "audit_reachability.py",
             "audit_recovery.py", "visual_pilot.py", "visual_data.py", "visual_continual.py", "balance.py", "cartpole.py", "continual.py",
             "run.py", "propagation.py", "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/witness_update.md")
    for seed in args.seeds:
        part = root / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "family": NAME, "horizon": reach.HORIZON,
                                         "short_horizon": SHORT_HORIZON, "constraints": CONSTRAINTS, "tolerance": TOLERANCE,
                                         "eye": str(args.eye), "planning": ar.CFG})
        meta = vp.metadata(hashes, args.device)
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        try:
            result = trial(eye, args.device, seed)
            elapsed = time.perf_counter() - started
            write_json(part / "metrics.json", {**result, "seconds": elapsed})
            meta["status"] = "ok"
            print(seed, result["archive_coverage"], {m: s["anchors"] for m, s in result["repair"].items()},
                  result["frontier"]["counts"], round(elapsed, 2), flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
