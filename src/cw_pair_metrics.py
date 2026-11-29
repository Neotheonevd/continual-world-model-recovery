"""Audit completed paired two-task Continual World development runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

from cw_metrics import summarize, unique_log


def load(run, names, seed, switch, cadence, last_task_steps=None):
    cfg = json.loads(unique_log(run, "config.json").read_text(encoding="utf-8"))
    if (cfg["task_list"] != names or cfg["seed"] != seed or cfg["steps_per_task"] != switch
            or cfg["log_every"] != cadence or cfg["batch_size"] != 512 or cfg["replay_size"] != switch * 2
            or cfg.get("last_task_steps") != last_task_steps):
        raise ValueError(f"Configuration does not match the paired task budget: {run}")
    path = unique_log(run, "progress.tsv")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    result = summarize(run, switch, 2, cadence, last_task_steps)
    old_column, new_column = (f"test/stochastic/{i}/{task}/success" for i, task in enumerate(names))
    prior, after = rows[:switch // cadence], rows[switch // cadence:]
    record = dict(
        config=cfg,
        progress_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        old_before_switch=fmean(float(row[old_column]) for row in prior[-5:]),
        old_after_switch_mean=fmean(float(row[old_column]) for row in after),
        new_last_five=result["final_per_task"][1],
        post_switch_wall_s=float(after[-1]["walltime"]) - float(prior[-1]["walltime"]),
        learning_curve=[[int(row["total_env_steps"]), float(row[old_column]), float(row[new_column])] for row in rows],
    )
    if cfg.get("feedback_arm") is not None:
        audit = [json.loads(line) for line in unique_log(run, "actor_core.jsonl").read_text(encoding="utf-8").splitlines()]
        if [(row["task"], row["event"]) for row in audit] != [(0, "start"), (0, "end"), (1, "start"), (1, "end")]:
            raise ValueError(f"Unexpected Actor core audit: {run}")
        if audit[1]["sha256"] != audit[2]["sha256"]:
            raise ValueError(f"The Actor changed before the second task began: {run}")
        frozen = cfg["feedback_arm"] == "frozen"
        if any(row["trainable"] == frozen for row in audit[2:]) or (
            frozen and audit[1]["sha256"] != audit[-1]["sha256"]
        ):
            raise ValueError(f"Incorrect shared Actor intervention: {run}")
        record["actor_core"] = audit
    fork = run / "fork.json"
    if fork.is_file():
        provenance = json.loads(fork.read_text(encoding="utf-8"))
        shared_steps = provenance["shared_steps"]
        if ("actor_core" not in record or not switch <= shared_steps < 2 * switch or shared_steps % cadence
                or (shared_steps > switch) != ("mid_task_sha256" in provenance)
                or provenance["actor_core_sha256"] != record["actor_core"][1]["sha256"]):
            raise ValueError(f"Task switch differs from the recorded source: {run}")
        record["fork"] = provenance
    if last_task_steps is not None:
        extension = json.loads(run.joinpath("budget_extension.json").read_bytes())
        if extension["first_task_steps"] != switch or extension["last_task_steps"] != last_task_steps:
            raise ValueError(f"The budget extension does not match the task order: {run}")
        source_path = unique_log(run.parent / extension["source"], "progress.tsv")
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != extension["previous_curve_sha256"]:
            raise ValueError(f"The completed parent curve differs from the recorded one: {run}")
        with source_path.open(newline="") as stream:
            original = [[int(row["total_env_steps"]), float(row[old_column]), float(row[new_column])]
                        for row in csv.DictReader(stream, delimiter="\t")]
        if original != record["learning_curve"][:len(original)]:
            raise ValueError(f"The extension did not reproduce all completed success evaluations: {run}")
        record["new_auc_after_short_budget"] = fmean(row[2] for row in record["learning_curve"][len(original):])
        record["budget_extension"] = extension
    return {**result, **record}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", metavar="NAME=RUN", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--tasks", nargs=2, default=["hammer-v1", "push-wall-v1"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--switch", type=int, default=300_000)
    parser.add_argument("--cadence", type=int, default=20_000)
    parser.add_argument("--after-step", type=int, help="also compare learning after a within-task fork")
    parser.add_argument("--last-task-steps", type=int, help="validate a longer second-task exposure")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cadence <= 0 or args.switch < 5 * args.cadence or args.switch % args.cadence or args.out.exists():
        parser.error("choose aligned training steps, five evaluations per task, and a new output file")
    if args.last_task_steps is not None and (args.last_task_steps <= args.switch or args.last_task_steps % args.cadence):
        parser.error("the second task must be longer and end on an evaluation boundary")
    results = {}
    for setting in args.run:
        name, directory = setting.split("=", 1)
        if name in results:
            parser.error("arm names must be distinct")
        results[name] = load(Path(directory), args.tasks, args.seed, args.switch, args.cadence, args.last_task_steps)
    feedback = [row for row in results.values() if "actor_core" in row]
    if feedback:
        source = feedback[0]
        prior_points = args.switch // args.cadence
        for row in feedback:
            if source["actor_core"][:2] != row["actor_core"][:2] or (
                source["learning_curve"][:prior_points] != row["learning_curve"][:prior_points]
            ):
                raise ValueError("Feedback arms did not share their first task")
    if args.reference not in results:
        parser.error("the reference arm must appear in the run list")
    reference = results[args.reference]
    metrics = ("old_success", "new_auc", "new_last_five", "old_after_switch_mean")
    if args.last_task_steps is not None:
        metrics = (*metrics, "new_auc_after_short_budget")
    mid_task = [row["fork"] for row in feedback if "mid_task_sha256" in row.get("fork", {})]
    if mid_task and args.after_step is None:
        raise ValueError("A within-task comparison needs its common fork step")
    if args.after_step is not None:
        after = args.after_step
        if len(mid_task) < 2 or not args.switch < after < 2 * args.switch or after % args.cadence:
            raise ValueError("A within-task comparison needs two or more arms from a common logged checkpoint")
        identity = ("source", "source_generation", "mid_task_sha256")
        if any(fork["shared_steps"] != after or any(fork[key] != mid_task[0][key] for key in identity)
               for fork in mid_task):
            raise ValueError("Within-task arms did not start from the same stored state")
        for row in results.values():
            boundary = after // args.cadence
            if row["learning_curve"][:boundary] != reference["learning_curve"][:boundary]:
                raise ValueError("Evaluation histories differ before the within-task intervention")
            row["new_auc_after_fork"] = fmean(row_at_time[2] for row_at_time in row["learning_curve"][boundary:])
        metrics = (*metrics, "new_auc_after_fork")
    deltas = {name: {metric: row[metric] - reference[metric] for metric in metrics}
              for name, row in results.items() if name != args.reference}
    output = dict(tasks=args.tasks, seed=args.seed, switch=args.switch, cadence=args.cadence,
                  reference=args.reference, arms=results, differences=deltas)
    if args.after_step is not None:
        output["after_step"] = args.after_step
    if args.last_task_steps is not None:
        output["last_task_steps"] = args.last_task_steps
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: {k: row[k] for k in ("old_before_switch", *metrics)}
                      for name, row in results.items()}, indent=2))


if __name__ == "__main__":
    main()
