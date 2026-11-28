"""Export disjoint action windows from the public LeWM Reacher Lance conversion."""

import argparse
import hashlib
from pathlib import Path

from lance.file import LanceFileReader
import numpy as np

from pusht_adaptation_windows import GROUPS
from pusht_lance_windows import values


SEEDS = (1847, 1861, 1867, 1871)


def load_rows(files):
    columns = ["episode_idx", "step_idx", "qpos", "qvel", "action"]
    episode, time, state, command, location = [], [], [], [], []
    for part, path in enumerate(files):
        table = LanceFileReader(path, columns=columns).read_all().to_table()
        episode.append(table["episode_idx"].to_numpy())
        time.append(table["step_idx"].to_numpy())
        state.append(np.concatenate((values(table, "qpos", 2), values(table, "qvel", 2)), axis=1))
        command.append(values(table, "action", 2))
        location.append(np.column_stack((np.full(len(table), part), np.arange(len(table)))))
    return tuple(np.concatenate(x, axis=0) for x in (episode, time, state, command, location))


def candidates(ep, time, state, command, order, length, *, evaluation):
    start, end = order[:-length], order[length:]
    valid = (ep[start] == ep[end]) & (time[end] - time[start] == length)
    valid &= ((ep[start] % 4) == 0) if evaluation else ((ep[start] % 4) != 0)
    if evaluation:
        angle = (state[start, :2] - state[end, :2] + np.pi) % (2 * np.pi) - np.pi
        valid &= np.linalg.norm(angle, axis=1) >= .35
    out = {}
    for i in np.flatnonzero(valid):
        move = command[order[i:i + length]]
        if np.isfinite(move).all() and np.max(np.abs(move)) <= 1:
            out.setdefault(int(ep[start[i]]), []).append(i)
    return out


def pack_images(paths, location, row_ids):
    lookup = {}
    for i, name in enumerate(paths):
        take = sorted({int(location[row, 1]) for row in row_ids if location[row, 0] == i})
        if take:
            pixels = LanceFileReader(name, columns=["pixels"]).take_rows(take).to_table()["pixels"].to_pylist()
            lookup.update({(i, r): np.frombuffer(im, dtype=np.uint8) for r, im in zip(take, pixels)})
    raw = [lookup[tuple(location[idx])] for idx in row_ids]
    sizes = np.asarray(list(map(len, raw)))
    images = np.zeros((len(raw), int(sizes.max())), dtype=np.uint8)
    for i, im in enumerate(raw):
        images[i, :len(im)] = im
    return images, sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--held", type=int, default=44)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--prefix", default="pipeline")
    parser.add_argument("--exclude-evaluation", type=Path, nargs="*", default=())
    args = parser.parse_args()
    files = sorted(args.shards)
    ep, time, state, command, location = load_rows(files)
    order = np.lexsort((time, ep))
    groups = candidates(ep, time, state, command, order, 20, evaluation=False)
    eval_group = candidates(ep, time, state, command, order, 25, evaluation=True)
    calibration = command[(ep % 4 != 0) & np.isfinite(command).all(axis=1)]
    remaining = np.asarray(sorted(eval_group))
    for folder in args.exclude_evaluation:
        for path in folder.glob("*.npz"):
            with np.load(path, allow_pickle=False) as existing:
                remaining = remaining[~np.isin(remaining, existing["episode"])]
    eval_dir = args.bundle / f"{args.prefix}_eval"
    train_dir = args.bundle / f"{args.prefix}_train"
    eval_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    hashes = []
    for file in files:
        with file.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        used = rng.choice(remaining, args.trials, replace=False)
        remaining = remaining[~np.isin(remaining, used)]
        selected = np.array([rng.choice(eval_group[int(i)]) for i in used])
        endpoints = order[selected + 25]
        images, sizes = pack_images(files, location, endpoints)
        np.savez_compressed(eval_dir / f"{seed}.npz", episode=used, step=time[order[selected]],
                            start=state[order[selected]], goal=state[endpoints, :2], images=images, sizes=sizes,
                            commands=np.stack([command[order[i:i+25]] for i in selected]),
                            norm_mean=calibration.mean(axis=0), norm_std=calibration.std(axis=0),
                            norm_count=len(calibration), shard_digests=hashes)
        unused = rng.permutation(sorted(groups))
        records = {}
        for name in GROUPS:
            size = args.train if name.startswith("train") or name == "memory" else args.held
            chosen = unused[:size]
            if len(chosen) != size:
                raise ValueError("Need more distinct Reacher episodes to keep the splits disjoint")
            unused = unused[size:]
            ids = np.array([rng.choice(groups[int(i)]) for i in chosen])
            records[name + "_episode"] = chosen
            records[name + "_start"] = state[order[ids]]
            records[name + "_goal"] = state[order[ids + 20], :2]
            records[name + "_commands"] = np.stack([command[order[i:i+20]] for i in ids])
        np.savez_compressed(train_dir / f"{seed}.npz", **records)
        print(seed, len(used), len(groups), len(calibration), flush=True)


if __name__ == "__main__":
    main()
