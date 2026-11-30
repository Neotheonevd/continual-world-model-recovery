"""Summarize paired validation outcomes for the two Adam-step studies."""

import json
from pathlib import Path

import numpy as np


def seed_metrics(record, method):
    data = record["data"]["validation"]
    deadline = max(map(int, data["nominal"]))
    old = data["nominal"][str(deadline)][method]
    new = data[record["adapted_profile"]][str(deadline)][method]
    closure = np.asarray(old["first_irreversible"])
    feasible = np.asarray(old["feasible_after_probe"], dtype=bool) | (closure > 0)
    return {
        "old": np.asarray(old["success"]),
        "new": np.asarray(new["success"]),
        "early": ((closure > 0) & (closure <= deadline // 2)).astype(int)[feasible],
    }


def summarize(root, stronger_method):
    snapshots = {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
                 for p in sorted(root.glob("*/metrics.json"))}
    assert len(snapshots) == 3
    for seed in snapshots:
        meta = json.loads((root / seed / "metadata.json").read_text(encoding="utf-8"))
        assert meta["status"] == "ok"
    result = {"seeds": list(snapshots), "run_seconds_per_seed": [r["seconds"] for r in snapshots.values()]}
    methods = next(iter(snapshots.values()))["training"]
    reference = [seed_metrics(r, stronger_method) for r in snapshots.values()]
    result["methods"] = {}
    for method in methods:
        metrics = [seed_metrics(r, method) for r in snapshots.values()]
        result["methods"][method] = {
            "counts": {k: [int(sum(row[k].sum() for row in metrics)), sum(len(row[k]) for row in metrics)]
                       for k in reference[0]},
            "seed_differences_pp": {
                k: [round(100 * (row[k] - ref[k]).mean(), 3) for row, ref in zip(metrics, reference, strict=True)]
                for k in reference[0]
            },
            "training": [r["training"][method] for r in snapshots.values()],
        }
    return result


if __name__ == "__main__":
    result = {
        "comparison": "prediction_terminal_tilt",
        "split": "frozen-v1-validation",
        "runs": {
            f"B{experiment}-{task}": summarize(
                Path("runs") / f"B{experiment}-{task}-{label}", "prediction_terminal_tilt")
            for experiment, label in ((73, "joint-projection"), (74, "replay-step-projection"))
            for task in ("cartpole", "acrobot")
        },
    }
    target = Path("analysis/benchmark_v1_joint_projection_results.json")
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
