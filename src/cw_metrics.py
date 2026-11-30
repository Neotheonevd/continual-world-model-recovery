"""Score CW logs and audit paired frozen/update actor runs."""

import argparse
import csv
from datetime import datetime
import hashlib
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
FORMAL_FORK_FILES = ("weights.index", "weights.data-00000-of-00001", "replay.npz",
                     "state.json", "progress.tsv", "actor_core.jsonl")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_log(run, filename):
    paths = list((run / "logs").rglob(filename))
    if len(paths) != 1:
        raise ValueError(f"Expected one {filename} under {run}, found {len(paths)}")
    return paths[0]


def summarize(run, steps_per_task=1_000_000, task_count=10, log_every=20_000, last_task_steps=None):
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
    total_steps = (task_count - 1) * steps_per_task + (last_task_steps or steps_per_task)
    expected_steps = sorted(set(range(log_every, total_steps, log_every)) | {total_steps})
    if [int(row["total_env_steps"]) for row in rows] != expected_steps:
        raise ValueError(f"Incomplete or unexpected evaluation cadence: {run}")
    curves = [[float(row[name]) for _, name in columns] for row in rows]
    if any(not 0 <= value <= 1 for row in curves for value in row):
        raise ValueError(f"Invalid success rate: {run}")
    active_scores = [[] for _ in columns]
    for step, row, scores in zip(expected_steps, rows, curves):
        expected_task = min((step - 1) // steps_per_task, task_count - 1)
        actual_task = int(row["train/active_env"])
        if expected_task != actual_task:
            raise ValueError(f"Unexpected task at step {step}: {run}")
        active_scores[actual_task].append(scores[actual_task])
    final = [fmean(point[idx] for point in curves[-5:]) for idx, _ in columns]
    own_task_end = [fmean(scores[-5:]) for scores in active_scores]
    auc = [fmean(scores) for scores in active_scores]
    task_names = [name.split("/")[3] for _, name in columns]
    evaluation_kinds = [("stochastic", 10)]
    if "test/deterministic/average_success" in rows[0]:
        evaluation_kinds.append(("deterministic", 1))
    evaluation_steps = sum(
        round(float(row[f"test/{mode}/{task_idx}/{task}/ep_length"]) * episodes)
        for row in rows
        for task_idx, task in enumerate(task_names)
        for mode, episodes in evaluation_kinds
    )
    probe_logs = list((run / "logs").rglob("transfer_probes.jsonl"))
    if len(probe_logs) > 1:
        raise ValueError(f"Multiple transfer-probe logs: {run}")
    probe_steps = sum(json.loads(line)["steps"] for path in probe_logs for line in path.read_text().splitlines())
    forgetting = [prior - end for prior, end in zip(own_task_end, final)]
    return dict(
        task_names=task_names,
        env_steps=total_steps,
        evaluation_steps=evaluation_steps,
        transfer_probe_steps=probe_steps,
        evaluations=len(rows),
        final_success=fmean(final),
        old_success=fmean(final[:-1]),
        new_auc=fmean(auc[1:]),
        final_per_task=final,
        auc_per_task=auc,
        forgetting=fmean(forgetting),
        forgetting_per_task=forgetting,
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
    return dict(
        initial_sha256=fixed[0]["sha256"], frozen_sha256=expected_hash,
        candidate_final_sha256=adapting[-1]["sha256"],
        trainable_actor_parameters_per_task={
            arm: [row["trainable_parameters"] for row in rows if row["event"] == "start"]
            for arm, rows in (("feedback-update", adapting), ("feedback-frozen", fixed))
        },
    )


def read_gpu_samples(paths):
    by_run = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["utc", "run", "pid", "gpu_memory_mib"]:
                raise ValueError(f"Unexpected GPU sampling format: {path}")
            for row in reader:
                instant = datetime.fromisoformat(row["utc"].replace("Z", "+00:00"))
                pid, memory = int(row["pid"]), int(row["gpu_memory_mib"])
                if instant.utcoffset() is None or pid <= 0 or memory < 0:
                    raise ValueError(f"Invalid GPU observation: {path}")
                observations = by_run.setdefault(row["run"], {})
                if observations.setdefault((instant, pid), memory) != memory:
                    raise ValueError(f"Conflicting GPU observations for {row['run']}")
    return by_run


def summarize_resources(run, gpu):
    segments, incomplete = [], []
    for path in sorted(run.glob("*resources*.txt")):
        fields = path.read_text(encoding="utf-8").splitlines()
        elapsed = next((line.rsplit("):", 1)[-1] for line in fields
                        if "Elapsed (wall clock) time (" in line), None)
        rss = next((line.rsplit(":", 1)[-1] for line in fields
                    if "Maximum resident set size (kbytes):" in line), None)
        status = next((line.rsplit(":", 1)[-1] for line in fields if "Exit status:" in line), None)
        if elapsed is not None:
            duration = sum(float(v) * 60**index for index, v in enumerate(reversed(elapsed.split(":"))))
        else:
            shell_time = next((match for line in fields
                               if (match := re.fullmatch(r"real\s+(\d+)m([\d.]+)s", line))), None)
            duration = (60 * int(shell_time[1]) + float(shell_time[2])) if shell_time else None
        if duration is None:
            incomplete.append(path.name)
            continue
        segments.append(dict(file=path.name, elapsed_s=duration, max_rss_kib=int(rss) if rss is not None else None,
                             exit_status=int(status) if status is not None else None))
    report = dict(process_segments=segments, incomplete_process_logs=incomplete,
                  logged_process_wall_s=sum(s["elapsed_s"] for s in segments) if segments else None,
                  max_logged_rss_kib=max((s["max_rss_kib"] for s in segments if s["max_rss_kib"] is not None),
                                         default=None))
    observations = gpu.get(run.name, {})
    times = sorted({instant for instant, _ in observations})
    report["gpu_samples"] = dict(
        count=len(observations), sampled_peak_mib=max(observations.values(), default=None),
        first=times[0].isoformat() if times else None, last=times[-1].isoformat() if times else None,
        largest_gap_s=max(((b - a).total_seconds() for a, b in zip(times, times[1:])), default=None),
    )
    return report


def audit_formal_config(config, arm, seed):
    expected = dict(seed=seed, tasks="CW10", steps_per_task=1_000_000, log_every=20_000,
                    multihead_archs=True, hide_task_id=True)
    if arm in ("perfect-memory", "feedback-update", "feedback-frozen"):
        expected.update(batch_size=512, buffer_type="reservoir", replay_size=10_000_000,
                        reset_buffer_on_task_change=False, cl_method=None)
        if arm.startswith("feedback-"):
            expected["feedback_arm"] = arm.removeprefix("feedback-")
    else:
        expected["cl_method"] = arm
    mismatches = {key: (config.get(key), value) for key, value in expected.items()
                  if key not in config or config[key] != value}
    if mismatches or config.get("task_list"):
        raise ValueError(f"Unexpected formal configuration for {arm} seed {seed}: {mismatches}")
    if arm == "perfect-memory" and config.get("feedback_arm") is not None:
        raise ValueError(f"Perfect Memory seed {seed} received feedback inputs")


def audit_formal_fork(update, frozen, prefix, seed, core):
    paired = [json.loads((arm / "fork.json").read_bytes()) for arm in (update, frozen)]
    source = f"{prefix}-feedback-prefix-s{seed}"
    if paired[1] != {**paired[0], "feedback_arm": "frozen"} or paired[0].get("feedback_arm") is not None:
        raise ValueError(f"Unexpected interventions at the feedback fork for seed {seed}")
    proof = paired[0]
    generation = proof["source_generation"]
    if (proof["source"] != source or proof["shared_steps"] != 1_000_000
            or re.fullmatch(r"1000000-[0-9a-f]{32}", generation) is None
            or proof["actor_core_sha256"] != core["frozen_sha256"]):
        raise ValueError(f"Feedback arms did not branch from the registered first task for seed {seed}")
    checkpoint = update.parent / source / "training-checkpoints" / generation
    expected = {name: file_sha256(checkpoint / name) for name in FORMAL_FORK_FILES}
    if proof.get("checkpoint_sha256") != expected:
        raise ValueError(f"Shared checkpoint verification failed for seed {seed}")
    first_task = (checkpoint / "progress.tsv").read_bytes().splitlines()
    for arm in (update, frozen):
        if unique_log(arm, "progress.tsv").read_bytes().splitlines()[:51] != first_task or len(first_task) != 51:
            raise ValueError(f"First-task evaluations differ from the shared checkpoint for {arm}")
    return proof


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
    parser.add_argument("--gpu-samples", type=Path, action="append", default=[],
                        help="Raw cw_sample_gpu CSV, repeat for multiple leases")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arms = (args.reference, "feedback-update", "feedback-frozen")
    results = {arm: {} for arm in arms}
    core_audit = {}
    fork_audit = {}
    resources = {}
    gpu = read_gpu_samples(args.gpu_samples)
    runtime_modes_across_seeds = set()
    single_task_auc = json.loads(args.official_single_task_auc.read_text(encoding="utf-8"))["single_task_auc"]
    for seed in range(5):
        directories = {arm: args.runs / f"{args.prefix}-{arm}-s{seed}" for arm in arms}
        matched_runtime_modes = set()
        feedback_configs = []
        for arm, directory in directories.items():
            config_bytes = unique_log(directory, "config.json").read_bytes()
            config = json.loads(config_bytes)
            audit_formal_config(config, arm, seed)
            if arm.startswith("feedback-"):
                feedback_configs.append({k: v for k, v in config.items() if k != "feedback_arm"})
            result = summarize(directory)
            result["config_sha256"] = hashlib.sha256(config_bytes).hexdigest()
            result["progress_sha256"] = hashlib.sha256(unique_log(directory, "progress.tsv").read_bytes()).hexdigest()
            resources[directory.name] = summarize_resources(directory, gpu)
            if tuple(result["task_names"]) != CW10_TASKS:
                raise ValueError(f"Unexpected task order: {directory}")
            learner_path = directory / "learner_mode.txt"
            learner = learner_path.read_text().strip() if learner_path.is_file() else "official"
            cadence_path = directory / "checkpoint_cadence.txt"
            cadence = int(cadence_path.read_text()) if cadence_path.is_file() else 0
            compiler_path = directory / "compiler_flags.json"
            compiler = json.loads(compiler_path.read_text()) if compiler_path.is_file() else {}
            block_path = directory / "update_block_size.txt"
            block_size = int(block_path.read_text()) if block_path.is_file() else 1
            migration = directory / "migration.json"
            result["learner_mode"] = learner
            result["checkpoint_cadence"] = cadence
            result["compiler_flags"] = compiler
            result["update_block_size"] = block_size
            if migration.is_file():
                result["compiler_migration"] = json.loads(migration.read_text(encoding="utf-8"))
            if arm in ("perfect-memory", "feedback-update", "feedback-frozen"):
                runtime = (learner, cadence, block_size, tuple(sorted(compiler.items())))
                matched_runtime_modes.add(runtime)
                runtime_modes_across_seeds.add(runtime)
            reference_auc = [float(single_task_auc[task]) for task in result["task_names"]]
            if any(not 0 <= value < 1 for value in reference_auc):
                raise ValueError("Official reference AUC must lie in [0, 1)")
            result["forward_transfer_per_task"] = [
                (value - baseline) / (1 - baseline)
                for value, baseline in zip(result["auc_per_task"], reference_auc)
            ]
            result["forward_transfer"] = fmean(result["forward_transfer_per_task"])
            results[arm][seed] = result
        if len(matched_runtime_modes) != 1:
            raise ValueError(f"SAC comparisons use unmatched learner modes for seed {seed}")
        if feedback_configs[0] != feedback_configs[1]:
            raise ValueError(f"Feedback comparisons differ beyond freezing for seed {seed}")
        update, frozen = directories["feedback-update"], directories["feedback-frozen"]
        core_audit[seed] = audit_core(update, frozen, 10)
        fork_audit[seed] = audit_formal_fork(update, frozen, args.prefix, seed, core_audit[seed])
        shared = args.runs / fork_audit[seed]["source"]
        resources[shared.name] = summarize_resources(shared, gpu)
    if len(runtime_modes_across_seeds) != 1:
        raise ValueError("SAC comparisons use unmatched learner modes across seeds")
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
        results=results, comparisons=comparisons, core_audit=core_audit, fork_audit=fork_audit,
        resources=resources,
        gpu_sample_sources=[dict(file=path.name, sha256=file_sha256(path)) for path in args.gpu_samples],
        old_gain_gate=reference["old_success"]["ci95"][0] > 0,
        new_noninferiority_gate=reference["new_auc"]["ci95"][0] > -0.05,
    )
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
