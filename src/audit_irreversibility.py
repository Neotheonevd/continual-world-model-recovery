"""Separate observable failure from the earlier loss of every physical continuation."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

import audit_reachability as reach
import audit_recovery as ar
import cartpole
from run import write_json
import visual_data as vd
import visual_pilot as vp


SEEDS = (1301, 1303, 1307, 1319, 1321, 1327)
HORIZON = 12
NAME = "cartpole"


def feasible(ports, context, state, alive, remaining):
    labels = np.zeros((len(state), 2), dtype=bool)
    for i, env in enumerate(ports):
        selected = (context == i) & alive
        if selected.any():
            labels[selected] = reach.enumerate_first(env, state[selected], remaining)
    return labels


def fixed_plan_outcomes(ports, context, state, alive, commands):
    states, keep = state.copy(), alive.copy()
    for t in range(commands.shape[1]):
        for i, env in enumerate(ports):
            active = (context == i) & keep
            states[active] = reach.advance(env, states[active], commands[active, t])
        keep &= ~vd.failed(NAME, states)
    return keep


def follow(ports, model, params, eye, device, history, past, cues, seed):
    n = len(history)
    alive = np.ones(n, dtype=bool)
    at_start = None
    exit_time, failed_time = np.full(n, -1), np.full(n, -1)
    generator = torch.Generator().manual_seed(seed + 113)
    false_alarms = 0
    recoverable_queries = 0
    for t in range(HORIZON):
        remaining = HORIZON - t
        current = history[:, -1]
        labels = feasible(ports, cues, current, alive, remaining)
        available = labels.any(axis=-1)
        if t == 0:
            at_start = available.copy()
            exit_time[~at_start] = 0
        elif not np.array_equal(exit_time == -1, available):
            raise AssertionError("Physical viability must match whether the path has already exited")
        bank = reach.draws(generator, n, device)
        pool, chosen = ar.pick(model, (params, params), NAME, eye, device, history, past, bank, (0, 0))
        plan = pool[np.arange(n), chosen, :remaining]
        actions = plan[:, 0]
        can_continue = labels[np.arange(n), (actions > 0).astype(int)]
        predicted_open_viable = fixed_plan_outcomes(ports, cues, current, alive, plan)
        if (predicted_open_viable & ~can_continue).any():
            raise AssertionError("A viable fixed plan must provide a viable continuation")
        false_alarms += int((can_continue & ~predicted_open_viable).sum())
        recoverable_queries += int(can_continue.sum())
        newly_unrecoverable = (exit_time == -1) & ~can_continue
        exit_time[newly_unrecoverable] = t + 1
        history, past = reach.execute_step(ports, cues, history, past, actions, alive)
        failed_time[(failed_time == -1) & ~alive] = t + 1
    assert np.array_equal(exit_time == -1, alive)
    affected = at_start & ~alive
    lead = failed_time[affected] - exit_time[affected]
    assert np.all(lead >= 0)
    return {"starts": n, "initially_impossible": int((~at_start).sum()), "failed": int((~alive).sum()),
            "entered_unrecoverable": int(affected.sum()), "lead_ge_2": int((lead >= 2).sum()),
            "lead_steps": lead.tolist(), "exit_times": exit_time.tolist(), "failure_times": failed_time.tolist(),
            "open_plan_false_alarms": false_alarms, "recoverable_action_queries": recoverable_queries}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eye", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    eye = vd.Eye().to(args.device)
    eye.load_state_dict(torch.load(args.eye, map_location=args.device, weights_only=True))
    eye.requires_grad_(False).eval()
    root = Path("runs/Q03-time-to-irreversibility")
    root.mkdir(parents=True, exist_ok=False)
    files = ("audit_irreversibility.py", "audit_reachability.py", "audit_recovery.py", "visual_pilot.py",
             "visual_data.py", "visual_continual.py", "balance.py", "cartpole.py", "continual.py", "run.py",
             "propagation.py", "adaptation.py", "protection.py")
    hashes = vp.save_sources(root, files, "configs/audit_irreversibility.md")
    for seed in SEEDS:
        part = root / str(seed)
        part.mkdir()
        meta = vp.metadata(hashes, args.device)
        write_json(part / "config.json", {"seed": seed, "family": NAME, "horizon": HORIZON,
                                         "eye": str(args.eye), "planning": ar.CFG})
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        ports = [cartpole.create(cue) for cue in ar.OLD]
        try:
            validation = reach.verify(ports, seed)
            model, initial, updates, mse = ar.train(NAME, seed, eye, args.device)
            initial_ports, history, past, cues, _ = vp.dry_starts(NAME, ar.OLD, ar.CFG["mpc_trials_per_regime"], seed * 83009 + 21)
            for env in initial_ports:
                env.close()
            labels = np.asarray([ar.OLD.index(c) for c in cues])
            params = {"old": initial, "ft": updates["ft"], "er": updates["er"]}
            outcomes = {m: follow(ports, model, weights, eye, args.device, history, past, labels, seed * 97103 + 79)
                        for m, weights in params.items()}
            elapsed = time.perf_counter() - started
            write_json(part / "metrics.json", {"outcomes": outcomes, "mse": mse, "simulator_max_error": validation,
                                              "seconds": elapsed})
            meta["status"] = "ok"
            print(seed, {m: (d["initially_impossible"], d["entered_unrecoverable"], d["lead_ge_2"])
                         for m, d in outcomes.items()}, round(elapsed, 2), flush=True)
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
