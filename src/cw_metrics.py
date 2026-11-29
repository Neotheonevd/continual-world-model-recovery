"""Score CW logs and audit paired frozen/update actor runs."""

import argparse
import csv
from itertools import product
import json
import math
import re
from pathlib import Path
from statistics import fmean, stdev


CW10_TASKS = (
    "hammer-v1", "push-wall-v1", "faucet-close-v1", "push-back-v1", "stick-pull-v1",
    "handle-press-side-v1", "push-v1", "shelf-place-v1", "window-close-v1", "peg-unplug-side-v1",
)


def unique_log(run, filename):
    paths = list((run / "logs").rglob(filename))
    if len(paths) != 1:
        raise ValueError(f"Expected one {filename} under {run}, found {len(paths)}")
    return paths[0]


def summarize(run, steps_per_task=1_000_000, task_count=10, log_every=20_000):
    if (run / "status.txt").read_text().strip() != "complete":
        raise ValueError(f"Run is incomplete: {run}")
    with unique_log(run, "progress.tsv").open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        rows = list(reader)
    columns = sorted(
        (int(match[1]), name)
        for name in (reader.fieldnames or ())
        if (match := re.fullmatch(r"test/stochastic/(\d+)/[^/]+/success", name))
    )
    if [idx for idx, _ in columns] != list(range(task_count)):
        raise ValueError(f"Missing task scores: {run}")
    total_steps = task_count * steps_per_task
    expected_steps = sorted(set(range(log_every, total_steps, log_every)) | {total_steps})
    if [int(row["total_env_steps"]) for row in rows] != expected_steps:
        raise ValueError(f"Incomplete or unexpected evaluation cadence: {run}")
    curves = [[float(row[name]) for _, name in columns] for row in rows]
    if any(not 0 <= value <= 1 for row in curves for value in row):
        raise ValueError(f"Invalid success rate: {run}")
    active_scores = [[] for _ in columns]
    for step, row, scores in zip(expected_steps, rows, curves):
        expected_task = (step - 1) // steps_per_task
        actual_task = int(row["train/active_env"])
        if expected_task != actual_task:
            raise ValueError(f"Unexpected task at step {step}: {run}")
        active_scores[actual_task].append(scores[actual_task])
    final = [fmean(point[idx] for point in curves[-5:]) for idx, _ in columns]
    own_task_end = [fmean(scores[-5:]) for scores in active_scores]
    auc = [fmean(scores) for scores in active_scores]
    return dict(
        task_names=[name.split("/")[3] for _, name in columns],
        env_steps=total_steps,
        evaluations=len(rows),
        final_success=fmean(final),
        old_success=fmean(final[:-1]),
        new_auc=fmean(auc[1:]),
        final_per_task=final,
        auc_per_task=auc,
        forgetting_per_task=[prior - end for prior, end in zip(own_task_end, final)],
        walltime_s=float(rows[-1]["walltime"]),
    )


def audit_core(update, frozen, task_count):
    def records(run):
        with unique_log(run, "actor_core.jsonl").open() as stream:
            entries = [json.loads(line) for line in stream]
        expected = [(task, event) for task in range(task_count) for event in ("start", "end")]
        if [(entry["task"], entry["event"]) for entry in entries] != expected:
            raise ValueError(f"Invalid actor core boundary records: {run}")
        return entries

    adapting, fixed = records(update), records(frozen)
    if adapting[:2] != fixed[:2]:
        raise ValueError("Actor shared weights differ before intervention")
    expected_hash = fixed[1]["sha256"]
    if any(record["trainable"] or record["sha256"] != expected_hash for record in fixed[2:]):
        raise ValueError("The frozen actor shared weights changed")
    if any(not record["trainable"] for record in adapting):
        raise ValueError("The candidate actor shared weights were frozen")
    return dict(initial_sha256=fixed[0]["sha256"], frozen_sha256=expected_hash,
                candidate_final_sha256=adapting[-1]["sha256"])


def paired_interval(differences):
    """Enumerate the paired, five-seed, percentile-bootstrap distribution."""
    if len(differences) != 5:
        raise ValueError("The formal comparison requires five paired seeds")
    draws = sorted(fmean(draw) for draw in product(differences, repeat=5))

    def percentile(probability):
        index = probability * (len(draws) - 1)
        lower, upper = math.floor(index), math.ceil(index)
        return draws[lower] + (index - lower) * (draws[upper] - draws[lower])

    mean = fmean(differences)
    half_width = 2.7764451051977987 * stdev(differences) / math.sqrt(5)
    return dict(mean=mean, ci95=[percentile(0.025), percentile(0.975)],
                paired_t_ci95=[mean - half_width, mean + half_width], differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--prefix", default="CW10")
    parser.add_argument("--reference", choices=("perfect-memory", "recall", "packnet", "ewc"),
                        default="perfect-memory")
    parser.add_argument("--official-single-task-auc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arms = (args.reference, "feedback-update", "feedback-frozen")
    results = {arm: {} for arm in arms}
    core_audit = {}
    single_task_auc = json.loads(args.official_single_task_auc.read_text(encoding="utf-8"))["single_task_auc"]
    for seed in range(5):
        directories = {arm: args.runs / f"{args.prefix}-{arm}-s{seed}" for arm in arms}
        for arm, directory in directories.items():
            config = json.loads(unique_log(directory, "config.json").read_text(encoding="utf-8"))
            if config.get("seed") != seed or config.get("tasks") != "CW10":
                raise ValueError(f"Unexpected seed or sequence: {directory}")
            result = summarize(directory)
            if tuple(result["task_names"]) != CW10_TASKS:
                raise ValueError(f"Unexpected task order: {directory}")
            reference_auc = [float(single_task_auc[task]) for task in result["task_names"]]
            if any(not 0 <= value < 1 for value in reference_auc):
                raise ValueError("Official reference AUC must lie in [0, 1)")
            result["forward_transfer_per_task"] = [
                (value - baseline) / (1 - baseline)
                for value, baseline in zip(result["auc_per_task"], reference_auc)
            ]
            results[arm][seed] = result
        core_audit[seed] = audit_core(directories["feedback-update"], directories["feedback-frozen"], 10)
    comparisons = {
        control: {
            metric: paired_interval([
                results["feedback-update"][seed][metric] - results[control][seed][metric]
                for seed in range(5)
            ])
            for metric in ("old_success", "new_auc", "final_success")
        }
        for control in (args.reference, "feedback-frozen")
    }
    reference = comparisons[args.reference]
    output = dict(
        results=results, comparisons=comparisons, core_audit=core_audit,
        old_gain_gate=reference["old_success"]["ci95"][0] > 0,
        new_noninferiority_gate=reference["new_auc"]["ci95"][0] > -0.05,
    )
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
