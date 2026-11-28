"""Export independent PushT training and validation trajectories as actions and states."""

import argparse
from pathlib import Path

from lance.file import LanceFileReader
import numpy as np

from pusht_lance_windows import values


SEEDS = (1621, 1627, 1637, 1657, 1663, 1667, 1669, 1693)
STEPS = 20
GROUPS = ("memory", "old_test", "train_0", "train_1", "train_2", "test_0", "test_1", "test_2")


def extract(shard, output, count, held, seeds):
    table = LanceFileReader(shard, columns=["episode_idx", "step_idx", "state", "action"]).read_all().to_table()
    episodes = table["episode_idx"].to_numpy()
    times = table["step_idx"].to_numpy()
    states = values(table, "state", 7)
    actions = values(table, "action", 2)
    order = np.lexsort((times, episodes))
    starts = order[:-STEPS]
    ends = order[STEPS:]
    candidate = (episodes[starts] == episodes[ends]) & (times[ends] - times[starts] == STEPS)
    candidate &= (episodes[starts] % 3 != 0) & np.isfinite(states[starts]).all(axis=-1)
    groups = {}
    for idx in np.flatnonzero(candidate):
        commands = actions[order[idx:idx + STEPS]]
        if np.isfinite(commands).all() and np.abs(commands).max() <= 1:
            groups.setdefault(int(episodes[starts[idx]]), []).append(idx)
    source = np.array(sorted(groups))
    output.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        rng = np.random.default_rng(seed * 104729 + 683)
        pool = rng.permutation(source)
        result = {}
        for group in GROUPS:
            size = count if group.startswith("train") or group == "memory" else held
            selected = pool[:size]
            if len(selected) != size:
                raise RuntimeError("The shard has insufficient disjoint episodes")
            pool = pool[size:]
            rows = [int(rng.choice(groups[i])) for i in selected]
            result[group + "_episode"] = selected
            result[group + "_start"] = states[starts[rows]]
            result[group + "_goal"] = states[ends[rows]]
            result[group + "_commands"] = np.stack([actions[order[i:i + STEPS]] for i in rows])
        np.savez_compressed(output / f"{seed}.npz", **result)
        print(seed, {name: len(result[name + "_episode"]) for name in GROUPS}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shard", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--train", type=int, default=128)
    ap.add_argument("--held", type=int, default=64)
    args = ap.parse_args()
    extract(args.shard, args.output, args.train, args.held, args.seeds)
