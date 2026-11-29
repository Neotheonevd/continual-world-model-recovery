"""Compare an interrupted-and-resumed CW run with an uninterrupted control."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from cw_metrics import unique_log


def progress(directory):
    if (directory / "status.txt").read_text().strip() != "complete":
        raise ValueError(f"Run is incomplete: {directory}")
    with unique_log(directory, "progress.tsv").open(newline="") as source:
        records = list(csv.DictReader(source, delimiter="\t"))
    for record in records:
        record.pop("walltime")
    return records


def compare_weights(control, resumed, model):
    prefixes = (str(directory / "checkpoints" / model) for directory in (control, resumed))
    original, recovered = [tf.train.load_checkpoint(prefix) for prefix in prefixes]
    names = set(original.get_variable_to_shape_map()) - {"_CHECKPOINTABLE_OBJECT_GRAPH"}
    if names != set(recovered.get_variable_to_shape_map()) - {"_CHECKPOINTABLE_OBJECT_GRAPH"}:
        raise ValueError(f"Checkpoint variables differ for {model}")
    mismatch = []
    digest = hashlib.sha256()
    for name in sorted(names):
        source = original.get_tensor(name)
        if not np.array_equal(source, recovered.get_tensor(name)):
            mismatch.append(name)
        digest.update(name.encode("utf-8"))
        digest.update(source.tobytes())
    return dict(variables=len(names), differing=mismatch, control_sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("resumed", type=Path)
    parser.add_argument("--require-identical", action="store_true")
    args = parser.parse_args()
    control = progress(args.control)
    resumed = progress(args.resumed)
    if [row["total_env_steps"] for row in control] != [row["total_env_steps"] for row in resumed]:
        raise ValueError("Evaluation steps differ between runs")
    weights = {
        name: compare_weights(args.control, args.resumed, name)
        for name in ("actor", "critic1", "critic2", "target_critic1", "target_critic2")
    }
    audit_files = [list((run / "logs").rglob("actor_core.jsonl")) for run in (args.control, args.resumed)]
    if any(audit_files):
        if [len(paths) for paths in audit_files] != [1, 1]:
            raise ValueError("Actor audit logs must be present for both feedback runs")
        matching_audit = audit_files[0][0].read_bytes() == audit_files[1][0].read_bytes()
    else:
        matching_audit = None
    result = dict(
        steps=[int(row["total_env_steps"]) for row in control],
        differing_row_keys=[sorted(key for key in left if left[key] != right[key])
                            for left, right in zip(control, resumed)],
        matching_tsv_rows=control == resumed,
        matching_actor_audit=matching_audit,
        weights=weights,
    )
    print(json.dumps(result, indent=2))
    if args.require_identical and (control != resumed or matching_audit is False or
                                    any(weight["differing"] for weight in weights.values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
