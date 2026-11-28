"""Check the predeclared B01 paired resource and signal criteria."""

import argparse
from pathlib import Path
import statistics

from summarize import read_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    rows = read_experiment(args.run_dir)
    if len(rows) != 72 or any(meta["status"] != "ok" for _, meta, _ in rows):
        raise SystemExit("B01 did not finish all 72 runs successfully")
    useful_replay = []
    for family in ("point", "pendulum"):
        rows_family = [(cfg, data) for cfg, _, data in rows if cfg["family"] == family]
        uniform = [data for cfg, data in rows_family if cfg["method"] == "uniform"]
        no = [data for cfg, data in rows_family if cfg["method"] == "no_replay"]
        advantage = statistics.mean(d["random_old_regret"] - d["primary_old_regret"] for d in uniform)
        useful = statistics.mean(r["primary_old_regret"] for r in no) - statistics.mean(
            r["primary_old_regret"] for r in uniform)
        useful_replay.append(useful > 0.0)
        max_vram = max(d["cuda_peak_reserved_bytes"] for _, d in rows_family)
        print(f"{family} random minus ER={advantage:.4f} no replay minus ER={useful:.4f}, "
              f"peak reserved={max_vram/2**20:.1f} MiB")
        if advantage < 0.10 or max_vram > 8 * 2**30:
            raise SystemExit("B01 signal or resource gate failed")
        for d in uniform + no:
            if d["budget"]["train_groups"] != 960 * 36 - 12:
                raise SystemExit("B01 input budget mismatch")
        if useful <= 0.0:
            print(f"{family} offers no uniform replay improvement under this gate")
    if not any(useful_replay):
        raise SystemExit("B01 replay offers no improvement in either family")


if __name__ == "__main__":
    main()
