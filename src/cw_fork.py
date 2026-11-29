"""Start a CW feedback arm from an audited first-task checkpoint."""

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path


def fork(source, child, scale, freeze, anchor_mode, anchor_data, anchor_step_projection=False):
    with source.joinpath("run.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if child.exists():
            raise FileExistsError(child)
        generation = source.joinpath("training-checkpoints/latest").read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9]+-[0-9a-f]{32}", generation):
            raise ValueError("Invalid source checkpoint generation")
        checkpoint = source / "training-checkpoints" / generation
        state = json.loads(checkpoint.joinpath("state.json").read_text(encoding="utf-8"))
        config = json.loads(checkpoint.joinpath("config.json").read_text(encoding="utf-8"))
        audit = [json.loads(row) for row in checkpoint.joinpath("actor_core.jsonl").read_text().splitlines()]
        if (config.get("feedback_arm") != "update" or config.get("core_step_scale", 1) != 1 or "anchor_mode" in config
                or state["step"] != config["steps_per_task"] or len(config["task_list"]) < 2
                or audit[-1]["event"] != "end" or audit[-1]["task"] != 0
                or not state["actor_core_trainable"]):
            raise ValueError("The source must stop at the end of task zero with a trainable feedback core")

        if freeze:
            change = dict(feedback_arm="frozen")
        elif anchor_mode is None:
            change = {} if scale == 1 else dict(core_step_scale=scale)
        else:
            metadata = json.loads(anchor_data.with_suffix(".json").read_text(encoding="utf-8"))
            digest = hashlib.sha256(anchor_data.read_bytes()).hexdigest()
            actor_source = metadata["source"]
            if (not metadata["passes_support"] or metadata["dataset_sha256"] != digest
                    or actor_source["run"] != source.name
                    or actor_source["checkpoint"] != f"training-checkpoints/{generation}/weights"):
                raise ValueError("Anchor data must pass the support gate and come from this exact checkpoint")
            change = dict(anchor_mode=anchor_mode, anchor_sha256=digest, anchor_weight=0.5)
        if anchor_step_projection:
            change["anchor_step_projection"] = True
        config.update(change)
        with tempfile.TemporaryDirectory(prefix=".cw-fork-", dir=child.parent) as directory:
            staged = Path(directory) / child.name
            dest = staged / "training-checkpoints" / generation
            shutil.copytree(checkpoint, dest)
            dest.joinpath("config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            dest.parent.joinpath("latest").write_text(generation + "\n", encoding="ascii")
            provenance = dict(source=source.name, source_generation=generation, shared_steps=state["step"],
                              actor_core_sha256=audit[-1]["sha256"], **change)
            staged.joinpath("fork.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
            staged.rename(child)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_run")
    parser.add_argument("child_run")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--core-step-scale", type=float)
    mode.add_argument("--freeze-core", action="store_true")
    mode.add_argument("--anchor-mode", choices=("sensitive", "matched", "directional", "direction-shuffled"))
    parser.add_argument("--anchor-data", type=Path)
    parser.add_argument("--anchor-step-projection", action="store_true")
    args = parser.parse_args()
    for name in (args.source_run, args.child_run):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            parser.error("invalid run identifier")
    if args.core_step_scale is not None and not 0 < args.core_step_scale <= 1:
        parser.error("the forked scale must be in (0, 1]")
    if bool(args.anchor_mode) != bool(args.anchor_data):
        parser.error("anchor mode and data must be specified together")
    if args.anchor_step_projection and args.anchor_mode not in ("directional", "direction-shuffled"):
        parser.error("step projection requires a directional anchor arm")
    child = Path("runs") / args.child_run
    if child.exists():
        parser.error("the child run already exists")
    print(json.dumps(fork(Path("runs") / args.source_run, child, args.core_step_scale, args.freeze_core,
                          args.anchor_mode, args.anchor_data, args.anchor_step_projection), indent=2))


if __name__ == "__main__":
    main()
