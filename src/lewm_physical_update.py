"""Measure when shared model updates help beyond identical observation feedback."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from build_benchmark_v1 import visual_plant
import lewm_visited_timing as timing
import lewm_visual_conditional_replay as visual
import pusht_continual as replay
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv


PROFILES = {"pusht": "block_mass_const_inertia_150", "reacher": "link_mass_130"}


class MassPlant(visual.Plant):
    def __init__(self, task, data, index, profile, training=False):
        super().__init__(task, data, index, "nominal", training=training)
        if profile != "nominal":
            visual_plant(self.env, task, profile)


def add_mode(features, mode):
    if not torch.is_tensor(mode):
        column = features.new_full((*features.shape[:-1], 1), mode)
    else:
        column = mode.reshape((len(features),) + (1,) * (features.ndim - 1)).expand(*features.shape[:-1], 1)
    return torch.cat((features, column), dim=-1)


class MassPredictor(nn.Module):
    def __init__(self, base, latent_width):
        super().__init__()
        self.model = deepcopy(base)
        self.residual = nn.Sequential(nn.Linear(2 * latent_width, 64), nn.GELU(), nn.Linear(64, latent_width))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def action_encoder(self, actions):
        return self.model.action_encoder(actions)

    def predict(self, states, actions):
        features, mode = states[..., :-1], states[..., -1:]
        predicted = self.model.predict(features, actions)
        correction = self.residual(torch.cat((features, predicted), dim=-1))
        return torch.cat((predicted + mode * correction, mode), dim=-1)


def learn_modes(template, old, new, args, seed, update_shared):
    candidate = deepcopy(template)
    groups = [{"params": candidate.residual.parameters(), "lr": args.lr}]
    if update_shared:
        for module in (candidate.model.action_encoder, candidate.model.pred_proj):
            module.requires_grad_(True)
            groups.append({"params": module.parameters(), "lr": args.lr / 10})
    loss = replay.DynamicsLoss(candidate)
    optimizer = torch.optim.AdamW(groups)
    streams = [torch.Generator(device=args.device).manual_seed(seed + offset) for offset in (931, 0)]
    samples = [(add_mode(values, mode), commands) for mode, (values, commands) in enumerate((old, new))]
    for _ in range(args.updates):
        current = []
        for (values, commands), rng in zip(samples, streams, strict=True):
            pick = torch.randint(len(values), (args.batch,), generator=rng, device=args.device)
            current.append(loss(values[pick], commands[pick]).mean())
        objective = current[1] + .5 * current[0]
        if not torch.isfinite(objective):
            raise ValueError("Physical adaptation diverged")
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    return candidate.eval().requires_grad_(False)


def mode_error(model, before, after, commands, stats):
    batch_size = len(before)
    modes = before.new_tensor([0, 1]).repeat(batch_size)
    before = add_mode(before.repeat_interleave(2, dim=0), modes)
    commands = (before.new_tensor(commands) - stats[0]) / stats[1]
    normalized = commands.flatten(1).repeat_interleave(2, dim=0).reshape(2 * batch_size, 1, 1, -1)
    latents = sv.rollout(model, before, normalized)[:, 0, 0, :-1]
    return (latents.reshape(batch_size, 2, -1) - after[:, None]).square().mean(-1)


@torch.no_grad()
def evaluate(base, model, estimator, validation, args, stats, seed, profile, oracle=False):
    goals = visual.batch_encode(base, validation["frames"], args.device)
    guess_count = true_count = search = evidence = 0
    hits = []
    true_mode = int(profile != "nominal")
    for start in range(0, len(goals), args.parallel):
        indices = range(start, min(start + args.parallel, len(goals)))
        plants = [MassPlant(args.task, validation, index, profile) for index in indices]
        goal = goals[indices.start:indices.stop]
        score = goal.new_zeros((len(goal), 2))
        try:
            for step in range(0, sv.BUDGET, sv.BLOCK):
                if all(plant.hit for plant in plants):
                    break
                observed = timing.encode(base, plants, args)
                horizon = min(sv.HORIZON, (sv.BUDGET - step) // sv.BLOCK)
                options = args
                target, state = goal, observed
                if not step:
                    planner = base
                elif estimator is None:
                    planner = model
                    options = argparse.Namespace(**{**vars(args), "samples": args.samples + 1})
                else:
                    residual = mode_error(estimator, before, observed, commands, stats)
                    minimum = residual.min(-1, keepdim=True).values
                    score = .9 * score - 2 * (residual - minimum) / minimum.clamp_min(1e-7)
                    evidence += 2 * len(plants)
                    mode = score.argmax(-1)
                    active = [not plant.hit for plant in plants]
                    guess_count += sum(active)
                    true_count += int((mode[active] == true_mode).sum())
                    if oracle:
                        mode = mode.new_full(mode.shape, true_mode)
                    state, target = add_mode(state, mode), add_mode(target, mode)
                    planner = model
                proposed = visual.planner(planner, state, target, options, seed * 7919 + start * 101 + step, stats, horizon)
                search += len(plants) * options.samples * options.rounds * horizon
                commands = proposed[:, :sv.BLOCK]
                timing.apply(plants, commands)
                before = observed
            hits.extend(plant.hit for plant in plants)
        finally:
            for plant in plants:
                plant.env.close()
    return dict(hit=hits, searches=search, inference_predictions=evidence, mode_queries=guess_count,
                correct_mode_queries=true_count)


def read(path, sha256):
    if timing.digest(path) != sha256:
        raise ValueError(f"Frozen split hash mismatch for {path}")
    return bridge.load_windows(path)


def verify_witnesses(args, validation, regimes):
    records = {}
    for regime in regimes:
        result = []
        for index, commands in enumerate(validation["commands"]):
            plant = MassPlant(args.task, validation, index, regime)
            try:
                padded = np.zeros((sv.BUDGET, commands.shape[-1]), dtype=commands.dtype)
                horizon = min(len(commands), sv.BUDGET)
                padded[:horizon] = commands[:horizon]
                plant.execute(padded)
                result.append(plant.hit)
            finally:
                plant.env.close()
        records[regime] = result
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--task", choices=tuple(PROFILES), required=True)
    parser.add_argument("--data", type=Path, default=Path("bench/v1"))
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--holdout", type=Path, default=Path("bench/lewm/author-holdout"))
    evaluation.add_argument("--v1-validation", action="store_true", help="Use the manifest-checked v1 validation split")
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--published-action-stats", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=25111)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--updates", type=int, default=96)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--smoke-scenes", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest = args.data / "MANIFEST.json"
    splits = json.loads(manifest.read_bytes())["tasks"][args.task]["splits"]
    train = splits["train"]
    training = read(args.data / train["file"], train["sha256"])
    if args.v1_validation:
        val = splits["validation"]
        evaluation_sha = val["sha256"]
        validation = read(args.data / val["file"], evaluation_sha)
    else:
        original = json.loads((args.holdout / f"{args.task}.json").read_bytes())
        evaluation_sha = original["dataset_sha256"]
        validation = read(args.holdout / f"{args.task}.npz", evaluation_sha)
        if list(validation["episode"]) != original["kept_episode"]:
            raise ValueError("Holdout did not reproduce the recorded episode order")
    if set(training["episode"]) & set(validation["episode"]):
        raise ValueError("Invalid train/holdout partition")
    if args.smoke_scenes is not None:
        count = len(validation["episode"])
        if not 0 < args.smoke_scenes <= count:
            parser.error("choose a positive smoke count within the holdout")
        validation = {k: v[:args.smoke_scenes] if isinstance(v, (np.ndarray, list))
                      and np.ndim(v) > 0 and len(v) == count else v for k, v in validation.items()}
    with np.load(args.published_action_stats, allow_pickle=False) as calibration:
        stats = tuple(torch.as_tensor(calibration[key], dtype=torch.float32, device=args.device)
                      for key in ("norm_mean", "norm_std"))

    root = Path("runs") / args.name
    root.mkdir(parents=True, exist_ok=False)
    plan = "lewm_v1_physical_transfer.md" if args.v1_validation else "lewm_physical_update.md"
    (root / "plan.md").write_bytes((Path("configs") / plan).read_bytes())
    details = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    sources = (Path(__file__).name, "build_benchmark_v1.py", "lewm_visited_timing.py", *visual.SOURCES)
    write_json(root / "config.json", {**details, "episode": validation["episode"].tolist(),
                                     "source": {name: timing.digest(Path(__file__).with_name(name)) for name in sources},
                                     "manifest_sha256": timing.digest(manifest), "holdout_sha256": evaluation_sha,
                                     "scaler_sha256": timing.digest(args.published_action_stats),
                                     "model_sha256": timing.digest(args.bundle / args.task / "weights.pt")})
    base = sv.load_model(args.bundle, args.task, args.device)
    profile = PROFILES[args.task]
    write_json(root / "witnesses.json", verify_witnesses(args, validation, ("nominal", profile)))
    old, new = (visual.collect(base, training, args, regime, stats, make_plant=MassPlant)
                for regime in ("nominal", profile))
    # The two adaptation arms start from the same residual head and backbone.
    torch.manual_seed(args.seed)
    template = MassPredictor(base, old[0].shape[-1]).to(args.device).eval()
    fixed = learn_modes(template, old, new, args, args.seed, False)
    updated = learn_modes(template, old, new, args, args.seed, True)
    replayed = deepcopy(base)
    lr = args.lr / 10 if args.task == "pusht" else args.lr
    replay.train(replayed, new, old, "er", argparse.Namespace(**{**vars(args), "lr": lr}), args.seed)

    for arm, model, estimator, oracle in (("replay", replayed, None, False), ("freeze", fixed, fixed, False),
                                          ("update", updated, fixed, False), ("oracle_update", updated, fixed, True)):
        for regime in ("nominal", profile):
            start = time.perf_counter()
            rows = evaluate(base, model, estimator, validation, args, stats, args.seed, regime, oracle)
            write_json(root / f"{arm}-{regime}.json", {**rows, "seconds": time.perf_counter() - start})
            print(args.task, arm, regime, sum(bool(x) for x in rows["hit"]), flush=True)
    write_json(root / "status.json", {"status": "complete", "ended": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
