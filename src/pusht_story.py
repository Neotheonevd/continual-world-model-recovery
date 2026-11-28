"""Recover real frames for one already audited PushT takeover trial."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

import pusht_continual as pc
import pusht_data_bridge as bridge
import standard_visual as sv
from run import write_json


@torch.no_grad()
def replay(base, adapted, data, case, seed, device, output):
    group_size = 8
    group = case // group_size * group_size
    focus = case - group
    index = range(group, group + group_size)
    stats = tuple(torch.as_tensor(data[k], device=device) for k in ("norm_mean", "norm_std"))
    goal = sv.encode(base, [data["frames"][i] for i in index], device)
    frames = {}
    Image.fromarray(data["frames"][case]).save(output / "goal.png")
    for label, first, expected in (("original", base, True), ("updated", adapted, False)):
        envs = [sv.make_env(bridge.TASK) for _ in index]
        try:
            for env, i in zip(envs, index):
                bridge.initialize(env, data, i)
            frames["start"] = sv.shown_frame(envs[focus])
            completed = [False] * len(envs)
            for t in (0, 25):
                current = sv.encode(base, [sv.shown_frame(env) for env in envs], device)
                rng = torch.Generator(device=device).manual_seed(19742 * seed + 131 * group + t)
                model = first if t == 0 else base
                plan = bridge.cem(model, current, goal, 300, 30, rng)
                commands = sv.decode_actions(plan, *stats).flatten(1, 2).cpu().numpy()
                for i, (env, actions) in enumerate(zip(envs, commands)):
                    if not completed[i]:
                        completed[i] = bridge.step(env, actions)
                frames[f"{label}-{t+25}"] = sv.shown_frame(envs[focus])
                if t == 0 and completed[focus]:
                    raise RuntimeError("The example was intended to remain unfinished at the changeover")
            if completed[focus] != expected:
                raise RuntimeError("Recomputed episode outcomes did not match the archive")
        finally:
            for env in envs:
                env.close()
    for name, frame in frames.items():
        Image.fromarray(frame).save(output / f"{name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--case", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("exports/pusht_story"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    bundle = Path("bench/lewm")
    base = sv.load_model(bundle, bridge.TASK, "cuda")
    root = bundle / bridge.TASK
    data = bridge.load_windows(root / "continual_eval" / f"{args.seed}.npz")
    training = pc.load(root / "continual_train" / f"{args.seed}.npz")
    training_args = SimpleNamespace(device="cuda", updates=140, batch=24, lr=.00035)
    _, models, _, _, _, _ = pc.fit_models(base, data, training, args.seed, training_args, ("ft",))
    args.output.mkdir(parents=True, exist_ok=True)
    replay(base, models["ft"], data, args.case, args.seed, "cuda", args.output)
    write_json(args.output / "record.json", {"training_seed": args.seed, "case_index": args.case,
                                             "dataset_episode": int(data["episode"][args.case]),
                                             "start_step": int(data["step"][args.case]),
                                             "first_half_models": ["frozen", "ft"], "second_half_model": "frozen",
                                             "old_goal_completed": [True, False]})


if __name__ == "__main__":
    main()
