"""Extract normalization and disjoint evaluation windows from a PushT Lance shard."""

import argparse
import hashlib
from pathlib import Path

from lance.file import LanceFileReader
import numpy as np


SEEDS = (1601, 1607, 1609, 1613)
STEPS = 25


def values(table, name, width):
    return table[name].combine_chunks().values.to_numpy().reshape(len(table), width)


def extract(path, output, size, seeds=SEEDS, exclude=()):
    scalar = LanceFileReader(path, columns=["episode_idx", "step_idx", "state", "action"])
    table = scalar.read_all().to_table()
    episode = table["episode_idx"].to_numpy()
    time = table["step_idx"].to_numpy()
    states = values(table, "state", 7)
    actions = values(table, "action", 2)
    finite = np.isfinite(actions).all(axis=1)
    calibration = actions[(episode % 3 != 0) & finite]
    mean, scale = calibration.mean(axis=0), calibration.std(axis=0)
    order = np.lexsort((time, episode))
    order = order[episode[order] % 3 == 0]
    end = order[STEPS:]
    start = order[:-STEPS]
    position = np.linalg.norm(states[start, :4] - states[end, :4], axis=1)
    rotation = np.abs(((states[start, 4] - states[end, 4]) + np.pi) % (2 * np.pi) - np.pi)
    valid = (episode[start] == episode[end]) & (time[end] - time[start] == STEPS)
    valid &= (position >= 20) | (rotation >= np.pi / 9)
    valid &= np.isfinite(states[start]).all(axis=1) & np.isfinite(states[end]).all(axis=1)
    groups = {}
    for idx in np.flatnonzero(valid):
        block = actions[order[idx:idx + STEPS]]
        if np.isfinite(block).all() and np.abs(block).max() <= 1:
            groups.setdefault(int(episode[start[idx]]), []).append(idx)
    remaining = np.setdiff1d(np.array(sorted(groups)), np.asarray(exclude))
    image_reader = LanceFileReader(path, columns=["pixels"])
    with path.open("rb") as shard:
        digest = hashlib.file_digest(shard, "sha256").hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        source = rng.choice(remaining, size, replace=False)
        indices = [rng.choice(groups[int(i)]) for i in source]
        remaining = remaining[~np.isin(remaining, source)]
        goals = [int(end[idx]) for idx in indices]
        pixels = image_reader.take_rows(sorted(goals)).to_table()["pixels"].to_pylist()
        goal_image = dict(zip(sorted(goals), pixels))
        moves = [actions[order[idx:idx + STEPS]].tolist() for idx in indices]
        # Pad byte arrays to a common size without object arrays or pickle.
        images = [np.frombuffer(goal_image[goal], dtype=np.uint8) for goal in goals]
        storage = np.zeros((size, max(map(len, images))), dtype=np.uint8)
        for i, item in enumerate(images):
            storage[i, :len(item)] = item
        np.savez_compressed(output / f"{seed}.npz", episode=source, step=time[start[indices]],
                            start=states[start[indices]], goal=states[goals], commands=np.array(moves),
                            images=storage, sizes=np.array(list(map(len, images))),
                            norm_mean=mean, norm_std=scale, norm_count=len(calibration), shard_sha256=digest)
        print(seed, len(source), len(calibration), mean.tolist(), scale.tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--exclude-evaluation", nargs="*", type=Path, default=())
    args = parser.parse_args()
    excluded = []
    for folder in args.exclude_evaluation:
        for existing in folder.glob("*.npz"):
            with np.load(existing, allow_pickle=False) as old:
                excluded.extend(old["episode"])
    extract(args.shard, args.output, args.size, args.seeds, excluded)
