"""Verify which first actions admit a true finite-horizon CartPole continuation."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

import audit_recovery as ar
import cartpole
from run import write_json
import visual_data as vd
import visual_pilot as vp


SEEDS = (1231, 1237, 1249, 1259)
TIMES = (0, 4, 8, 12)
HORIZON = 12
NAME = "cartpole"


def advance(env, states, action):
    x, angle, speed, rotation = np.moveaxis(states, -1, 0)
    c, s = np.cos(angle), np.sin(angle)
    temp = (action * env.force_mag + env.polemass_length * rotation ** 2 * s) / env.total_mass
    a_theta = (env.gravity * s - c * temp) / (env.length * (4.0 / 3.0 - env.masspole * c ** 2 / env.total_mass))
    a_x = temp - env.polemass_length * a_theta * c / env.total_mass
    return np.stack((x + env.tau * speed, angle + env.tau * rotation,
                     speed + env.tau * a_x, rotation + env.tau * a_theta), axis=-1)


def verify(ports, seed):
    rng = np.random.default_rng(seed + 17)
    error = 0.0
    for env in ports:
        if env.kinematics_integrator != "euler":
            raise ValueError("CartPole must use the same Euler integrator as the enumerator")
        for q, action in zip(cartpole.initial(64, rng), vd.actions(NAME, rng, (64,))):
            vd.restore(NAME, env, q)
            actual = vd.advance(NAME, env, action)
            error = max(error, float(np.abs(advance(env, q, action) - actual).max()))
    if error > 1e-12:
        raise AssertionError(f"Vectorized simulator mismatch {error}")
    return error


def enumerate_first(env, initial, horizon=HORIZON):
    state = initial[:, None, :].astype(np.float64)
    alive = np.ones((len(state), 1), dtype=bool)
    for _ in range(horizon):
        state = np.stack((advance(env, state, -1), advance(env, state, 1)), axis=-2).reshape(len(state), -1, 4)
        alive = np.repeat(alive, 2, axis=-1) & ~vd.failed(NAME, state)
    return alive.reshape(len(state), 2, -1).any(axis=-1)


def draws(rng, n, device):
    return torch.randn(ar.CFG["mpc_iterations"], n, ar.CFG["mpc_candidates"], ar.CFG["mpc_horizon"], 2,
                       generator=rng).to(device)


def first_action(model, params, eye, device, history, previous, bank, policy):
    pool, index = ar.pick(model, params, NAME, eye, device, history, previous, bank, (policy, policy))
    return pool[np.arange(len(index)), index, 0]


def execute_step(ports, cues, history, past, actions, alive):
    state = history[:, -1].copy()
    for i, env in enumerate(ports):
        chosen = (cues == i) & alive
        state[chosen] = advance(env, state[chosen], actions[chosen])
    alive &= ~vd.failed(NAME, state)
    return np.concatenate((history[:, 1:], state[:, None]), 1), np.concatenate((past[:, 1:], actions[:, None]), 1)


def get_snapshots(ports, model, params, eye, device, seed):
    initial, history, past, labels, _ = vp.dry_starts(NAME, ar.OLD, ar.CFG["mpc_trials_per_regime"], seed)
    for e in initial:
        e.close()
    context = np.asarray([ar.OLD.index(c) for c in labels])
    snapshots = [(0, "shared", history, past, context)]
    for policy, tag in enumerate(("old", "updated")):
        past_poses, past_actions = history.copy(), past.copy()
        alive = np.ones(len(context), dtype=bool)
        rng = torch.Generator().manual_seed(seed + 42)
        for t in range(1, TIMES[-1] + 1):
            if not alive.any():
                break
            picked = first_action(model, params, eye, device, past_poses, past_actions,
                                  draws(rng, len(alive), device), policy)
            past_poses, past_actions = execute_step(ports, context, past_poses, past_actions, picked, alive)
            if t in TIMES and alive.any():
                snapshots.append((t, tag, past_poses[alive], past_actions[alive], context[alive]))
    return snapshots


def continuation(ports, model, params, eye, device, history, past, cues, seed):
    n = len(cues)
    poses, actions, contexts = np.tile(history, (2, 1, 1)), np.tile(past, (2, 1)), np.tile(cues, 2)
    available = np.ones(2 * n, dtype=bool)
    poses, actions = execute_step(ports, contexts, poses, actions, np.repeat((-1, 1), n), available)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(1, HORIZON):
        bank = draws(rng, n, device).repeat(1, 2, 1, 1, 1)
        picked = first_action(model, params, eye, device, poses, actions, bank, 0)
        poses, actions = execute_step(ports, contexts, poses, actions, picked, available)
    return available.reshape(2, n).T


def measure(ports, model, params, eye, device, snapshot, seed):
    t, side, history, past, cues = snapshot
    n = len(history)
    viable = np.zeros((n, 2), dtype=bool)
    for i, env in enumerate(ports):
        rows = cues == i
        if rows.any():
            viable[rows] = enumerate_first(env, history[rows, -1])
    recovered = continuation(ports, model, params, eye, device, history, past, cues, seed + 377)
    if (recovered & ~viable).any():
        raise AssertionError("The reference found a path outside the exhaustive set")
    bank = draws(torch.Generator().manual_seed(seed + 999), n, device)
    selected = np.stack([(first_action(model, params, eye, device, history, past, bank, i) > 0).astype(int)
                         for i in range(2)], axis=-1)
    real = np.take_along_axis(viable, selected, axis=-1)
    reference = np.take_along_axis(recovered, selected, axis=-1)
    harmed_physically = real[:, 0] & ~real[:, 1]
    harmed_for_reference = reference[:, 0] & ~reference[:, 1]
    return {"time": t, "source": side, "queries": n, "both_physically_viable": int(viable.all(axis=-1).sum()),
            "neither_physically_viable": int((~viable.any(axis=-1)).sum()),
            "reference_disagrees_in_both_viable": int((viable.all(axis=-1) & (recovered.sum(axis=-1) == 1)).sum()),
            "choice_changed": int((selected[:, 0] != selected[:, 1]).sum()),
            "physical_harm": int(harmed_physically.sum()), "reference_harm": int(harmed_for_reference.sum()),
            "reference_harm_without_physical_harm": int((harmed_for_reference & ~harmed_physically).sum()),
            "physical_harm_without_reference_harm": int((harmed_physically & ~harmed_for_reference).sum()),
            "physical_rescue": int((~real[:, 0] & real[:, 1]).sum()),
            "reference_rescue": int((~reference[:, 0] & reference[:, 1]).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eye", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    eye = vd.Eye().to(args.device)
    eye.load_state_dict(torch.load(args.eye, map_location=args.device, weights_only=True))
    eye.requires_grad_(False).eval()
    root = Path("runs/Q01-physical-reachability")
    root.mkdir(parents=True, exist_ok=False)
    files = ("audit_reachability.py", "audit_recovery.py", "visual_pilot.py", "visual_data.py", "visual_continual.py",
             "balance.py", "cartpole.py", "continual.py", "run.py", "propagation.py", "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/audit_reachability.md")
    for seed in SEEDS:
        part = root / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "horizon": HORIZON, "timesteps": TIMES,
                                         "family": NAME, "eye": str(args.eye), "planning": ar.CFG})
        meta = vp.metadata(hashes, args.device)
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        ports = [cartpole.create(cue) for cue in ar.OLD]
        try:
            error = verify(ports, seed)
            model, warm, adapted, _ = ar.train(NAME, seed, eye, args.device)
            params = (warm, adapted["ft"])
            rows = get_snapshots(ports, model, params, eye, args.device, seed * 77023 + 91)
            probe = [measure(ports, model, params, eye, args.device, row, seed * 13337 + 31 * i)
                     for i, row in enumerate(rows)]
            write_json(part / "metrics.json", {"snapshots": probe, "simulator_max_error": error,
                                              "seconds": time.perf_counter() - started})
            meta["status"] = "ok"
            columns = ("queries", "physical_harm", "reference_harm", "reference_harm_without_physical_harm")
            print(seed, {k: sum(r[k] for r in probe) for k in columns}, round(time.perf_counter() - started, 2), flush=True)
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
