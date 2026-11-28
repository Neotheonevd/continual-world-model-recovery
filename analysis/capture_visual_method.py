"""Replay an archived S06 case for the English algorithm figure."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

import pusht_continual as pc
import pusht_data_bridge as bridge
import standard_visual as sv
from visual_actuator_context import ActionAdapter, calibrate, evidence, fit, prepare_starts
from visual_recovery_pipeline import REACHER_DRIFT


def save(env, name, out):
    Image.fromarray(sv.shown_frame(env)).save(out / f"{name}.png")


def take(env, raw, gain, task, midpoint=None):
    trace = []
    for action in raw:
        _, _, complete, _, _ = env.step(bridge.apply_gain(action, gain))
        trace.append(sv.observation(env, task)[:2].tolist())
        if midpoint is not None and len(trace) == 8:
            save(env, midpoint[0], midpoint[1])
        if complete:
            return trace, True
    return trace, False


@torch.no_grad()
def capture(base, models, scene, args, seed, gain, case, cutoff, observations, scores, out):
    prefix, finished, _, _, goal, _, _ = observations
    scores = scores[case]
    best_new = int(scores[1:].argmin()) + 1
    route = best_new if scores[0] - scores[best_new] > cutoff else 0
    if route != 3 or finished[case]:
        return None
    Image.fromarray(scene["frames"][case]).save(out / "goal.png")
    traces = {}
    for name, index in (("selected", route), ("original", 0)):
        env = sv.make_env(args.task)
        try:
            bridge.initialize(env, scene, case, args.task)
            save(env, "initial", out)
            probe, _ = take(env, prefix[case], gain, args.task)
            save(env, "after_probe", out)
            positions = [*probe]
            done = False
            for t, horizon in ((5, 5), (30, 4)):
                obs = sv.encode(base, [sv.shown_frame(env)], args.device)
                rng = torch.Generator(device=args.device).manual_seed(seed * 5167 + t * 7181 + case)
                draws = torch.randn((args.rounds, 1, args.samples, horizon, sv.BLOCK, 2),
                                    generator=rng, device=args.device)
                plan = bridge.cem(models[index], obs, goal[case:case+1], args.samples, args.rounds, None,
                                  horizon=horizon, draws=draws)
                commands = sv.decode_actions(plan[0], models[0].mean, models[0].scale).flatten(0, 1).cpu().numpy()
                if not done:
                    midpoint = ("moving", out) if name == "selected" and t == 5 else None
                    path, done = take(env, commands, gain, args.task, midpoint)
                    positions.extend(path)
                save(env, f"{name}_{t + horizon * sv.BLOCK}", out)
            traces[name] = {"success": done, "positions": positions}
        finally:
            env.close()
    if not traces["selected"]["success"] or traces["original"]["success"]:
        return None
    return {"seed": seed - 2563, "case": case, "qualifying_episode": int(scene["episode"][case]),
            "selected": route, "errors": scores.tolist(), "cutoff": cutoff, "probe_actions": prefix[case].tolist(),
            "traces": traces}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("exports/method_replay"))
    parser.add_argument("--task", choices=("pusht", "reacher"), default="reacher")
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(device="cuda", task=opts.task, samples=160, rounds=16, parallel=8)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    seed = 1847
    bundle = Path("bench/lewm")
    model = sv.load_model(bundle, args.task, args.device)
    training = pc.load(bundle / opts.task / "pipeline_train" / f"{seed}.npz")
    evaluation = bridge.load_windows(bundle / opts.task / "pipeline_eval" / f"{seed}.npz")
    stats = tuple(torch.as_tensor(evaluation[k], device=args.device) for k in ("norm_mean", "norm_std"))
    models = [ActionAdapter(model, torch.eye(2, device=args.device), stats)]
    drift = pc.DRIFT if opts.task == "pusht" else REACHER_DRIFT
    for i, gain in enumerate(drift):
        examples = pc.record(model, stats, training, f"train_{i}", gain, args.device, args.task)
        models.append(fit(model, examples, stats, seed * 733 + i, 90))
    calibration = pc.record(model, stats, training, "old_test", pc.NOMINAL, args.device, args.task)
    gain = np.asarray(drift[-1], dtype=np.float32)
    changed, _ = pc.shifted_goals(evaluation, gain, opts.task)
    deployment_seed = seed + 2563
    cutoff = calibrate(models, calibration)
    observations = prepare_starts(model, models, changed, args, deployment_seed, gain, "planned", 0)
    errors = evidence(models, observations[2], observations[3], observations[5]).cpu().numpy()
    cases = (0,) if opts.task == "pusht" else (0, 1, 2, 5, 6, 7, 8, 12, 13, 16)
    for case in cases:
        meta = capture(model, models, changed, args, deployment_seed, gain, case, cutoff, observations, errors, opts.out)
        if meta and len(meta["traces"]["selected"]["positions"]) >= 19:
            break
    else:
        raise RuntimeError("The selected illustrative cases did not reproduce")
    meta["task"] = opts.task
    meta["adapters"] = [item.matrix.cpu().tolist() for item in models]
    group = {k.removeprefix("train_2_"): v for k, v in training.items() if k.startswith("train_2_")}
    env = sv.make_env(opts.task)
    try:
        bridge.initialize(env, group, 0, opts.task, training=True)
        save(env, "train_0", opts.out)
        for index, action in enumerate(group["commands"][0], start=1):
            env.step(bridge.apply_gain(action, gain))
            if index in (5, 10):
                save(env, f"train_{index}", opts.out)
    finally:
        env.close()
    meta["training_episode"] = int(group["episode"][0])
    (opts.out / "record.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(meta["errors"], meta["cutoff"], {k: x["success"] for k, x in meta["traces"].items()})


if __name__ == "__main__":
    main()
