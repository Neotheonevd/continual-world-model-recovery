"""Test interpolation of a visual dynamics memory on a previously unseen actuator map."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from visual_actuator_context import ActionAdapter, prepare_starts, fit
from visual_recovery_pipeline import REACHER_DRIFT


SEEDS = (2003, 2011, 2017, 2027)


class BatchAdapter(ActionAdapter):
    def action_encoder(self, encoded):
        n, horizon, _ = encoded.shape
        raw = encoded.reshape(len(self.matrix), -1, horizon, sv.BLOCK, 2) * self.scale + self.mean
        applied = torch.einsum("bij,bnhsj->bnhsi", self.matrix, raw.clamp(-1,1)).clamp(-1,1)
        return self.base.action_encoder(((applied-self.mean)/self.scale).reshape(n, horizon, -1))


def matrix(gain, device):
    result = torch.as_tensor(gain, device=device, dtype=torch.float32)
    return torch.diag(result) if result.ndim == 1 else result


def interpolation(bases):
    return torch.cat((bases, *(a[None] + torch.arange(1,8,device=a.device)[:,None,None] * (b-a)[None] / 8
                               for a,b in itertools.combinations(bases, 2))))


@torch.no_grad()
def score(model, before, after, command, hypotheses, stats):
    raw = command.reshape(len(before), sv.BLOCK, 2) * stats[1] + stats[0]
    affected = torch.einsum("mij,bsj->bmsi", hypotheses, raw.clamp(-1,1)).clamp(-1,1)
    values = ((affected - stats[0]) / stats[1]).reshape(len(before), len(hypotheses), 1, -1)
    proposal = sv.rollout(model, before, values)[:, :, 0]
    return (proposal - after[:, None]).square().mean(-1)


def choose(cost, threshold):
    alternative, rank = cost[:,1:].min(-1)
    return torch.where(cost[:,0] - alternative > threshold, rank+1, 0)


def calibration(model, parts, bank, stats):
    states, moves = parts
    out = score(model, states[:,0], states[:,1], moves[:,0], bank, stats)
    delta = (out[:,0] - out[:,1:].min(-1).values).sort().values
    return max(0.0, float(delta[min(len(delta), int(np.ceil(.95 * (len(delta)+1))))-1]))


@torch.no_grad()
def close_loop(base, data, args, stats, seed, prefix, reached, goal, selected, true_gain):
    count = len(data["episode"])
    envs = [sv.make_env(args.task) for _ in range(count)]
    finished = list(reached)
    try:
        for i, env in enumerate(envs):
            bridge.initialize(env, data, i, args.task)
            if bridge.step(env, prefix[i], true_gain) != finished[i]:
                raise RuntimeError("Probe replay mismatch")
        for t, horizon in ((5,5), (30,4)):
            observations = sv.encode(base, [sv.shown_frame(e) for e in envs], args.device)
            for j in range(0, count, args.parallel):
                rows = slice(j, j + args.parallel)
                planner = BatchAdapter(base, selected[rows], stats)
                rng = torch.Generator(device=args.device).manual_seed(seed * 6077 + t * 37 + j)
                sequence = bridge.cem(planner, observations[rows], goal[rows], args.samples, args.rounds, rng, horizon=horizon)
                raw = sv.decode_actions(sequence, *stats).flatten(1,2).cpu().numpy()
                for i, a in enumerate(raw, start=j):
                    if not finished[i]:
                        finished[i] = bridge.step(envs[i], a, true_gain)
    finally:
        for env in envs:
            env.close()
    return [int(v) for v in finished]


def test_domain(base, data, args, stats, models, banks, thresholds, known, seed):
    n = len(data["episode"])
    ground = known.cpu().numpy()
    prefix, done, start, end, goal, movements, _ = prepare_starts(base, models, data, args, seed, ground, "planned", 0)
    choice_matrix = {"original": banks["discrete"][0].expand(n,-1,-1), "true_map": known.expand(n,-1,-1)}
    error = {}
    t0 = time.perf_counter()
    for mode, bank in banks.items():
        cost = score(base, start, end, movements, bank, stats)
        i = choose(cost, thresholds[mode])
        choice_matrix[mode] = bank[i]
        error[mode] = {"probe_mse": cost.gather(1,i[:,None])[:,0].cpu().tolist(),
                       "matrix_rms": (bank[i]-known).square().mean(dim=(-1,-2)).sqrt().cpu().tolist(),
                       "accepted_non_nominal": int((i != 0).sum())}
    select_seconds = time.perf_counter() - t0
    return {"methods": {mode: close_loop(base, data, args, stats, seed, prefix, done, goal, selected, ground)
                        for mode,selected in choice_matrix.items()}, "fit": error, "select_seconds": select_seconds}


def trial(base, scene, records, args, seed):
    params = pc.DRIFT if args.task == "pusht" else REACHER_DRIFT
    stats = tuple(torch.as_tensor(scene[k], device=args.device) for k in ("norm_mean", "norm_std"))
    identity = torch.eye(2, device=args.device)
    models = [ActionAdapter(base, identity, stats)]
    for i,gain in enumerate(params):
        source = pc.record(base, stats, records, f"train_{i}", gain, args.device, args.task)
        models.append(fit(base, source, stats, seed*733+i, args.steps))
    trained = torch.stack([m.matrix for m in models])
    candidates = {"discrete": trained, "interpolated": interpolation(trained)}
    old_validation = pc.record(base, stats, records, "old_test", pc.NOMINAL, args.device, args.task)
    thresholds = {mode: calibration(base, old_validation, options, stats) for mode,options in candidates.items()}
    unseen = .35*matrix(params[0], args.device) + .65*matrix(params[-1], args.device)
    changed, indices = pc.shifted_goals(scene, unseen.cpu().numpy(), args.task)
    return {"old": test_domain(base, scene, args, stats, models, candidates, thresholds, identity, seed),
            "new": test_domain(base, changed, args, stats, models, candidates, thresholds, unseen, seed+719),
            "unseen_matrix": unseen.cpu().tolist(), "learned_bank": trained.cpu().tolist(),
            "thresholds": thresholds, "new_scene_indices": indices, "choices": {k:len(v) for k,v in candidates.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sv.ENV_IDS)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--parallel", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base = sv.load_model(args.bundle, args.task, args.device)
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=False)
    files = ("unseen_actuator.py", "visual_actuator_context.py", "visual_recovery_pipeline.py", "pusht_continual.py",
             "pusht_data_bridge.py", "pusht_witness.py", "standard_visual.py", "protection.py", "propagation.py", "run.py")
    hashes = {}
    for name in files:
        raw = Path(__file__).with_name(name).read_bytes()
        (out / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    (out / "plan.md").write_bytes(Path("configs/unseen_actuator.md").read_bytes())
    for seed in args.seeds:
        group = args.bundle / args.task
        eval_path, train_path = (group / f"novel_{k}" / f"{seed}.npz" for k in ("eval", "train"))
        row = out / str(seed)
        row.mkdir()
        write_json(row / "config.json", {"seed": seed, "task": args.task, "fit_steps": args.steps,
                                        "samples": args.samples, "rounds": args.rounds,
                                        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
                                        "eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest()})
        meta = {"sources": hashes, "status": "running", "command": sys.argv,
                "started": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU"}
        write_json(row / "metadata.json", meta)
        start = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            result = trial(base, bridge.load_windows(eval_path), pc.load(train_path), args, seed)
            elapsed = time.perf_counter()-start
            write_json(row / "metrics.json", {**result, "seconds": elapsed,
                                             "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
            meta["status"] = "ok"
            print(seed, {d: {k:sum(v) for k,v in result[d]["methods"].items()} for d in ("old","new")}, round(elapsed,1), flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(row / "metadata.json", meta)


if __name__ == "__main__":
    main()
