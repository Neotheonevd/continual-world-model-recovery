"""Test local continuous action calibration on independent visual control scenes."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch

import lewm_feedback_conditioned_update as frame
import lewm_visual_conditional_replay as visual
import pusht_continual as replay
import pusht_data_bridge as bridge
import standard_visual as sv
from lewm_visited_timing import digest
from run import write_json


PROFILES = {
    "nominal": (0., 1., 0),
    "unseen_positive": (26., .85, 0),
    "unseen_negative": (-27., 1.12, 0),
}
ARMS = ("replay", "grid_update", "continuous_update", "continuous_frozen")


class ContinuousActionFrame(frame.ActionFrameEvidence):
    def __init__(self, base, stats, device):
        super().__init__(base, stats, device)
        coordinates = [(a / 20, g / .25) for g in self.FACTORS for a in self.ANGLES]
        self.coordinates = torch.tensor(coordinates, device=device, dtype=torch.float32)
        self.neighbors = []
        for dim in range(2):
            neighbor_pairs = []
            for point in coordinates:
                group = sorted((p for p in coordinates if p[1 - dim] == point[1 - dim]), key=lambda p: p[dim])
                index = group.index(point)
                low, high = group[max(index - 1, 0)], group[min(index + 1, len(group) - 1)]
                neighbor_pairs.append((coordinates.index(low), coordinates.index(high)))
            left, right = torch.tensor(neighbor_pairs, device=device).T
            width = self.coordinates[right, dim] - self.coordinates[left, dim]
            self.neighbors.append((left, right, width))

    def initial(self, target):
        scores = super().initial(target)
        return scores, target.new_zeros((*scores.shape, 2, 2)), target.new_zeros((*scores.shape, 2))

    def update(self, state, before, after, issued):
        scores, gram, rhs = state
        forecasts = self.forecasts(before, issued)
        residual = forecasts - after[:, None]
        scores, scale = self.accumulate(scores, residual)
        jacobian = torch.stack([(forecasts[:, right] - forecasts[:, left]) / width[None, :, None]
                                for left, right, width in self.neighbors], dim=-1)
        transposed = jacobian.transpose(-2, -1)
        normalizer = residual.shape[-1] * scale
        gram = .9 * gram + (transposed @ jacobian) / normalizer[..., None, None]
        rhs = .9 * rhs - (transposed @ residual[..., None])[..., 0] / normalizer[..., None]
        return scores, gram, rhs

    def choice(self, state):
        return super().choice(state[0])

    def matrices(self, state):
        mode = self.choice(state)
        rows = torch.arange(len(mode), device=mode.device)
        normal, rhs = state[1][rows, mode], state[2][rows, mode]
        ridge = .15 * normal.diagonal(dim1=-2, dim2=-1).sum(-1) + 1e-4
        # Solve these regularized symmetric 2 x 2 systems without a CUDA host sync.
        aa, ab, bb = normal[:, 0, 0] + ridge, normal[:, 0, 1], normal[:, 1, 1] + ridge
        determinant = (aa * bb - ab.square()).clamp_min(1e-8)
        adjustment = torch.stack((bb * rhs[:, 0] - ab * rhs[:, 1], aa * rhs[:, 1] - ab * rhs[:, 0]), dim=-1)
        angle, gain = (self.coordinates[mode] + (adjustment / determinant[:, None]).clamp(-.5, .5)).unbind(-1)
        angle = torch.deg2rad((20 * angle).clamp(min(self.ANGLES), max(self.ANGLES)))
        gain = (.25 * gain).clamp(min(self.FACTORS), max(self.FACTORS))
        c, s = angle.cos(), angle.sin()
        return gain[:, None, None] * torch.stack((c, s, -s, c), dim=-1).reshape(-1, 2, 2)


def verify_witnesses(args, validation):
    proofs = {}
    for profile in PROFILES:
        hits = []
        for index, commands in enumerate(validation["commands"]):
            plant = visual.Plant(args.task, validation, index, profile)
            try:
                inverse = np.linalg.inv(plant.matrix)
                plant.execute((commands @ inverse.T).clip(-1, 1))
                hits.append(plant.hit)
            finally:
                plant.env.close()
        proofs[profile] = hits
    return proofs


def evaluate_seed(base, old, new, validation, args, stats, seed, directory):
    adjusted = frame.effective_commands(new, old[0].new_tensor(visual.transform(35)), stats)
    shared, reference = deepcopy(base), deepcopy(base)
    replay.train(shared, adjusted, old, "mir", argparse.Namespace(**{**vars(args), "lr": args.lr / 10}), seed + 1253)
    reference_rate = args.lr / 10 if args.task == "pusht" else args.lr
    replay.train(reference, new, old, "er", argparse.Namespace(**{**vars(args), "lr": reference_rate}), seed + 1253)
    models = {
        "replay": (reference, None),
        "grid_update": (shared, frame.ActionFrameEvidence(base, stats, args.device)),
        "continuous_update": (shared, ContinuousActionFrame(base, stats, args.device)),
        "continuous_frozen": (base, ContinuousActionFrame(base, stats, args.device)),
    }
    for arm in args.arms:
        model, evidence = models[arm]
        for profile in PROFILES:
            tick = time.perf_counter()
            result = frame.evaluate(base, model, validation, args, profile, stats, seed, evidence)
            write_json(directory / f"{arm}-{profile}.json", {**result, "seconds": time.perf_counter() - tick})
            print(args.task, seed, arm, profile, np.count_nonzero(result["hit"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--task", choices=("pusht", "reacher"), required=True)
    parser.add_argument("--data", type=Path, default=Path("bench/v1"))
    parser.add_argument("--holdout", type=Path, default=Path("bench/lewm/author-holdout"))
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--published-action-stats", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--updates", type=int, default=96)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--seeds", type=int, nargs="+", default=(24301, 24317))
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--smoke-scenes", type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("run seeds and arms must be distinct")
    args.match_context_cost = True
    args.compare_frames = True
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    visual.PROFILES.update(PROFILES)

    manifest = args.data / "MANIFEST.json"
    definitions = json.loads(manifest.read_bytes())["tasks"][args.task]["splits"]
    train_path = args.data / definitions["train"]["file"]
    test_path = args.holdout / f"{args.task}.npz"
    holdout = json.loads(test_path.with_suffix(".json").read_bytes())
    if digest(train_path) != definitions["train"]["sha256"] or digest(test_path) != holdout["dataset_sha256"]:
        raise ValueError("Frozen train or holdout hash mismatch")
    training, validation = bridge.load_windows(train_path), bridge.load_windows(test_path)
    if set(training["episode"]) & set(validation["episode"]) or list(validation["episode"]) != holdout["kept_episode"]:
        raise ValueError("Train/holdout episode membership mismatch")
    if args.smoke_scenes is not None:
        if not 0 < args.smoke_scenes <= len(validation["episode"]):
            parser.error("choose a positive smoke count within the holdout")
        count = len(validation["episode"])
        validation = {key: value[:args.smoke_scenes] if isinstance(value, (list, np.ndarray))
                      and np.ndim(value) > 0 and len(value) == count else value
                      for key, value in validation.items()}
    with np.load(args.published_action_stats, allow_pickle=False) as calibration:
        stats = tuple(torch.as_tensor(calibration[key], device=args.device, dtype=torch.float32)
                      for key in ("norm_mean", "norm_std"))

    root = Path("runs") / args.name
    root.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    sources = (Path(__file__).name, "lewm_feedback_conditioned_update.py", "lewm_visited_timing.py", *visual.SOURCES)
    hashes = {name: digest(Path(__file__).with_name(name)) for name in sources}
    (root / "plan.md").write_bytes(Path("configs/lewm_continuous_frame.md").read_bytes())
    write_json(root / "config.json", {**config, "profiles": PROFILES, "episodes": validation["episode"].tolist(),
                                     "sources": hashes, "holdout_sha256": digest(test_path),
                                     "manifest_sha256": digest(manifest), "torch": torch.__version__,
                                     "action_stats_sha256": digest(args.published_action_stats),
                                     "weights_sha256": digest(args.bundle / args.task / "weights.pt")})
    write_json(root / "witnesses.json", verify_witnesses(args, validation))
    base = sv.load_model(args.bundle, args.task, args.device)
    old = visual.collect(base, training, args, "nominal", stats)
    new = visual.collect(base, training, args, "rotation_35", stats)
    for seed in args.seeds:
        directory = root / str(seed)
        directory.mkdir()
        start = time.perf_counter()
        evaluate_seed(base, old, new, validation, args, stats, seed, directory)
        write_json(directory / "status.json", {"status": "complete", "seconds": time.perf_counter() - start})
    write_json(root / "status.json", {"status": "complete", "ended": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
