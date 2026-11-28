"""Audit when a continual model update changes a physically recoverable decision."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import itertools
from pathlib import Path
import time

import numpy as np
import torch

import balance
from continual import sample_set
from propagation import step
from run import write_json
import visual_continual as vc
import visual_data as vd
import visual_pilot as vp


OLD = (-0.72, -0.22)
DRIFT = (*OLD, 0.47, 0.92)
NO_DRIFT = (*OLD, *OLD)
SEEDS = (1213, 1217, 1223, 1229)
CUTS = (0, 1, 4, 8, 12, 18, 24)
PAIRS = {"old_old": (0, 0), "old_new": (0, 1), "new_old": (1, 0), "new_new": (1, 1)}
CFG = {**vc.SETTINGS, "mpc_horizon": 12, "mpc_trials_per_regime": 40}


def train(family, seed, eye, device, *, extra_methods=()):
    torch.manual_seed(seed * 317 + 73)
    model = vp.VisualStep(CFG["width"]).to(device)
    initial = dict(model.named_parameters())
    phase_data, _, test = vc.prepare_shared(family, seed, eye, device, CFG, phases=DRIFT)
    fresh = [vd.materialize(raw, "history") for raw in phase_data]
    held = [vd.materialize(raw, "history") for raw in test]
    for raw in fresh[:2]:
        for i in range(CFG["warm_steps"]):
            initial = step(model, initial, raw, i * CFG["batch"], CFG["batch"], CFG["lr"])
    number = CFG["blocks"] * CFG["fork_steps"] * CFG["batch"]
    replay_rng = np.random.default_rng(seed * 1619)
    # Same clean benchmark split, different physical training streams after warm-up.
    in_domain = [vd.materialize(vd.collect(family, CFG["horizon"], number, 1, cue,
                                           27701 * seed + 311 * i, eye, device), "history")
                 for i, cue in enumerate(NO_DRIFT[2:])]
    updates = {method: initial for method in ("ft", "er", "in_domain", *extra_methods)}
    cache = vc.Replay(CFG["memory_budget"], seed * 109 + 49)
    for old in fresh[:2]:
        chosen = replay_rng.choice(len(old[0]), CFG["archive_draws"], replace=False)
        cache.append(sample_set(old, torch.as_tensor(chosen, device=device)))
    for drifting, same in zip(fresh[2:], in_domain):
        for j in range(0, number, CFG["batch"]):
            sl = slice(j, j + CFG["batch"])
            for method, now in updates.items():
                rows = same if method == "in_domain" else drifting
                updates[method] = vc.learn(model, now, tuple(x[sl] for x in rows), cache, method, CFG)
        chosen = replay_rng.choice(len(drifting[0]), CFG["archive_draws"], replace=False)
        cache.append(sample_set(drifting, torch.as_tensor(chosen, device=device)))
    errors = {key: {"old": float(np.mean([vp.regression_mse(model, p, r) for r in held[:2]])),
                    "new": float(np.mean([vp.regression_mse(model, p, r) for r in held[2:]]))}
              for key, p in {"old": initial, **updates}.items()}
    return model, initial, updates, errors


@torch.no_grad()
def pick(model, params, family, eye, device, histories, past, draws, pair):
    observed = vd.encode(histories, eye, family, device)
    action_history = torch.as_tensor(past[..., None], device=device, dtype=torch.float32)
    state, context = vd.features(observed)[:, -1], vd.context(observed, action_history, "history")
    first, last = pair
    cost = lambda path: vp.path_cost(family, path)
    pool, index = balance.plan(model, params[first], state, context, None, CFG, cost,
                               discrete=family == "cartpole", draws=draws, return_pool=True)
    if first != last:
        k = pool.shape[1]
        paths = balance.path(model, params[last], state[:, None].expand(-1, k, -1), pool,
                             context[:, None].expand(-1, k, -1))
        index = cost(paths).topk(6, largest=False).indices[:, 0]
    return pool[:, :, :, 0].cpu().numpy(), index.cpu().numpy()


def physical_plans(family, initial, cues, pool, favorite):
    """Run every final sampled path once from the same valid physical state."""
    envs = {cue: vd.make_env(family, cue) for cue in set(cues)}
    feasible = np.zeros(pool.shape[:2], dtype=bool)
    try:
        for i, (start, cue) in enumerate(zip(initial, cues)):
            env = envs[cue]
            for j, sequence in enumerate(pool[i]):
                vd.restore(family, env, start)
                for a in sequence:
                    if vd.failed(family, vd.advance(family, env, a)):
                        break
                else:
                    feasible[i, j] = True
    finally:
        for env in envs.values():
            env.close()
    bad = ~feasible[np.arange(len(initial)), favorite]
    missed = ~feasible.any(axis=1)
    return {"selected_fails": bad, "no_viable_sample": missed, "viable_not_selected": bad & ~missed}


def summarize(failures, opening, death_steps):
    """Exact paired contrasts for this physical trajectory bank."""
    a, b, c, d = (failures[name].astype(np.int8) for name in PAIRS)
    search = ((c - a) + (d - b)) / 2
    scorer = ((b - a) + (d - c)) / 2
    differences = np.stack([failures[f"switch_{cut}"].astype(np.int8) for cut in CUTS])
    gains = np.diff(differences, axis=0)
    assert np.array_equal(d - a, gains.sum(axis=0))
    assert np.array_equal(d - a, search + scorer)
    o0 = opening["old_old"]["selected_fails"].astype(np.int8)
    o1 = opening["new_new"]["selected_fails"].astype(np.int8)
    single_step = differences[1] - a
    open_delta = o1 - o0
    return {
        "starts": len(a), "failure": {m: float(x.mean()) for m, x in failures.items()},
        "search_effect": float(search.mean()), "scorer_effect": float(scorer.mean()),
        "interaction": float((d - c - b + a).mean()),
        "block_effects": gains.mean(axis=1).tolist(), "cut_steps": CUTS,
        "newly_failed": float(((d - a) == 1).mean()), "newly_rescued": float(((d - a) == -1).mean()),
        "net_update_failure": float((d - a).mean()),
        "open_bank": {mode: {key: float(x.mean()) for key, x in details.items()}
                      for mode, details in opening.items()},
        "open_delta": float(open_delta.mean()), "first_action_delta": float(single_step.mean()),
        "delta_disagreement": float((open_delta != single_step).mean()),
        "open_harm_rescued": int(((open_delta == 1) & (single_step <= 0)).sum()),
        "open_harm_count": int((open_delta == 1).sum()),
        "missed_first_action_harm": int(((open_delta <= 0) & (single_step == 1)).sum()),
        "first_action_harm_count": int((single_step == 1).sum()),
        "paired_outcomes": {name: {"terminal": outcome.astype(int).tolist(), "first_failure": death_steps[name].tolist()}
                            for name, outcome in failures.items()},
        "paired_opening": {mode: {key: x.astype(int).tolist() for key, x in details.items()}
                           for mode, details in opening.items()},
    }


def audit(family, seed, eye, device, model, params, *, starts=None, picker=None):
    if starts is None:
        initial_ports, history, past, cues, _ = vp.dry_starts(family, OLD, CFG["mpc_trials_per_regime"], seed)
        for env in initial_ports:
            env.close()
    else:
        history, past, cues = starts
    if picker is None:
        def picker(poses, actions, draws, pair, _cues):
            return pick(model, params, family, eye, device, poses, actions, draws, pair)
    n = len(cues)
    switches = {f"switch_{cut}": cut for cut in CUTS[1:-1]}
    branches = [*PAIRS, *switches]
    poses = np.tile(history, (len(branches), 1, 1))
    actions = np.tile(past, (len(branches), 1))
    conditions = np.tile(cues, len(branches))
    ports = [vd.make_env(family, cue) for cue in cues * len(branches)]
    death = np.full(len(ports), -1, dtype=int)
    rng = torch.Generator().manual_seed(seed + 21)
    detected = {}
    try:
        for env, initial in zip(ports, poses[:, -1]):
            vd.restore(family, env, initial)
        for t in range(CFG["mpc_steps"]):
            bank = torch.randn(CFG["mpc_iterations"], n, CFG["mpc_candidates"], CFG["mpc_horizon"], 2,
                               generator=rng).to(device)
            groups = defaultdict(list)
            for j, name in enumerate(branches):
                pair = PAIRS[name] if name in PAIRS else ((1, 1) if t < switches[name] else (0, 0))
                groups[pair].append(j)
            values = np.empty(len(ports))
            for pair, indices in groups.items():
                rows = np.concatenate([np.arange(j * n, (j + 1) * n) for j in indices])
                draws = bank.repeat(1, len(indices), 1, 1, 1)
                pool, chosen = picker(poses[rows], actions[rows], draws, pair, conditions[rows])
                values[rows] = pool[np.arange(len(rows)), chosen, 0]
                if t == 0 and pair in ((0, 0), (1, 1)):
                    mode = "old_old" if pair[0] == 0 else "new_new"
                    detected[mode] = physical_plans(family, history[:, -1], cues, pool[:n], chosen[:n])
            raw = poses[:, -1].copy()
            for i, env in enumerate(ports):
                if death[i] < 0:
                    raw[i] = vd.advance(family, env, values[i])
            death[(death < 0) & vd.failed(family, raw)] = t + 1
            poses = np.concatenate((poses[:, 1:], raw[:, None]), axis=1)
            actions = np.concatenate((actions[:, 1:], values[:, None]), axis=1)
    finally:
        for env in ports:
            env.close()
    death_steps = dict(zip(branches, death.reshape(len(branches), n)))
    death_steps[f"switch_{CUTS[0]}"] = death_steps["old_old"]
    death_steps[f"switch_{CUTS[-1]}"] = death_steps["new_new"]
    failures = {m: t > 0 for m, t in death_steps.items()}
    return summarize(failures, detected, death_steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eye", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("runs/Q00-closed-loop-recovery")
    root.mkdir(parents=True, exist_ok=False)
    files = ("audit_recovery.py", "visual_pilot.py", "visual_data.py", "visual_continual.py", "balance.py",
             "cartpole.py", "continual.py", "run.py", "propagation.py", "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/audit_recovery.md")
    eye = vd.Eye().to(args.device)
    eye.load_state_dict(torch.load(args.eye, map_location=args.device, weights_only=True))
    eye.requires_grad_(False).eval()
    for family, seed in itertools.product(vp.FAMILIES, SEEDS):
        directory = root / f"{family}-{seed}"
        directory.mkdir()
        meta = vp.metadata(hashes, args.device)
        write_json(directory / "config.json", {**CFG, "seed": seed, "family": family, "eye": str(args.eye),
                                               "drift": DRIFT, "in_domain": NO_DRIFT, "switches": CUTS})
        write_json(directory / "metadata.json", meta)
        begin = time.perf_counter()
        try:
            model, earlier, later, errors = train(family, seed, eye, args.device)
            audits = {m: audit(family, 69017 * seed + 29, eye, args.device, model, (earlier, p))
                      for m, p in later.items()}
            wall = time.perf_counter() - begin
            write_json(directory / "metrics.json", {"audits": audits, "mse": errors, "seconds": wall})
            meta["status"] = "ok"
            print(directory.name, {m: [round(d["net_update_failure"], 4), round(d["delta_disagreement"], 4)]
                                   for m, d in audits.items()}, round(wall, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(directory / "metadata.json", meta)


if __name__ == "__main__":
    main()
