"""Recalculate author CW20 baselines and single-task references from cw_logs.zip."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import fmean, median
import zipfile

from cw_metrics import CW10_TASKS


def iter_runs(archive, split):
    prefix = f"saved_logs/{split}/"
    for name in sorted(archive.namelist()):
        if not name.startswith(prefix) or not name.endswith("/config.json"):
            continue
        config = json.loads(archive.read(name))
        with archive.open(name.removesuffix("config.json") + "progress.tsv") as stream:
            rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8"), delimiter="\t"))
        yield config, rows


def build_reference(archive_path):
    single = defaultdict(dict)
    baseline = defaultdict(dict)
    with zipfile.ZipFile(archive_path) as archive:
        for config, rows in iter_runs(archive, "single"):
            task = config["task"]
            if task not in CW10_TASKS or config["steps"] != 1_000_000 or len(rows) != 50:
                continue
            if [int(row["total_env_steps"]) for row in rows] != list(range(20_000, 1_000_001, 20_000)):
                continue
            if config["seed"] in single[task]:
                raise ValueError(f"Duplicate single-task seed for {task}")
            single[task][config["seed"]] = [float(row[f"test/stochastic/0/{task}/success"]) for row in rows]

        for config, rows in iter_runs(archive, "cl"):
            if config["tasks"] != "CW20" or config["steps_per_task"] != 1_000_000 or len(rows) != 1000:
                continue
            if [int(row["total_env_steps"]) for row in rows] != list(range(20_000, 20_000_001, 20_000)):
                continue
            method = config.get("cl_method")
            if method in (None, "None"):
                method = "perfect-memory" if config["buffer_type"] == "reservoir" else "finetuning"
            if config["seed"] in baseline[method]:
                raise ValueError(f"Duplicate CW20 seed for {method}")
            final = fmean(float(row["test/stochastic/average_success"]) for row in rows[-5:])
            baseline[method][config["seed"]] = final

    digest = hashlib.sha256()
    with archive_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    def budget_summary(curves, budget):
        prefixes = [values[:budget // 20_000] for values in curves.values()]
        tail = [fmean(values[-5:]) for values in prefixes]
        return dict(runs=len(prefixes), mean_auc=fmean(fmean(values) for values in prefixes),
                    mean_tail5=fmean(tail), median_tail5=median(tail),
                    no_success_runs=sum(not any(values) for values in prefixes),
                    tail5_at_least_40_percent=sum(score >= .4 for score in tail))

    return dict(
        source_archive_sha256=digest.hexdigest(),
        single_task_auc={task: fmean(fmean(curve) for curve in single[task].values()) for task in CW10_TASKS},
        single_task_run_count={task: len(single[task]) for task in CW10_TASKS},
        single_task_budget_reference={task: {str(budget): budget_summary(single[task], budget)
                                             for budget in (300_000, 600_000, 1_000_000)}
                                      for task in CW10_TASKS},
        archived_cw20={method: dict(runs=len(scores), final_success=fmean(scores.values()))
                       for method, scores in sorted(baseline.items())},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build_reference(args.archive), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
