"""Audit completed paired two-task Continual World development runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

from cw_metrics import summarize, unique_log


def load(run, names, seed, switch, cadence):
    cfg = json.loads(unique_log(run, "config.json").read_text(encoding="utf-8"))
    if (cfg["task_list"] != names or cfg["seed"] != seed or cfg["steps_per_task"] != switch
            or cfg["log_every"] != cadence or cfg["batch_size"] != 512 or cfg["replay_size"] != switch * 2):
        raise ValueError(f"Configuration does not match the paired task budget: {run}")
    path = unique_log(run, "progress.tsv")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    result = summarize(run, switch, 2, cadence)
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
        if ("actor_core" not in record or provenance["shared_steps"] != switch
                or provenance["actor_core_sha256"] != record["actor_core"][1]["sha256"]):
            raise ValueError(f"Task switch differs from the recorded source: {run}")
        record["fork"] = provenance
    return {**result, **record}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", metavar="NAME=RUN", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--tasks", nargs=2, default=["hammer-v1", "push-wall-v1"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--switch", type=int, default=300_000)
    parser.add_argument("--cadence", type=int, default=20_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cadence <= 0 or args.switch < 5 * args.cadence or args.switch % args.cadence or args.out.exists():
        parser.error("choose aligned training steps, five evaluations per task, and a new output file")
    results = {}
    for setting in args.run:
        name, directory = setting.split("=", 1)
        if name in results:
            parser.error("arm names must be distinct")
        results[name] = load(Path(directory), args.tasks, args.seed, args.switch, args.cadence)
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
    deltas = {name: {metric: row[metric] - reference[metric] for metric in metrics}
              for name, row in results.items() if name != args.reference}
    output = dict(tasks=args.tasks, seed=args.seed, switch=args.switch, cadence=args.cadence,
                  reference=args.reference, arms=results, differences=deltas)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: {k: row[k] for k in ("old_before_switch", *metrics)}
                      for name, row in results.items()}, indent=2))


if __name__ == "__main__":
    main()
