"""Start a CW feedback arm from an audited training checkpoint."""

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from cw_metrics import CW10_TASKS, FORMAL_FORK_FILES, file_sha256, unique_log


def fork(source, child, scale, freeze, anchor_mode, anchor_data, anchor_step_projection=False, checkpoint_location=None):
    with source.joinpath("run.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if child.exists():
            raise FileExistsError(child)
        if checkpoint_location is None:
            generation = source.joinpath("training-checkpoints/latest").read_text(encoding="ascii").strip()
            checkpoint = source / "training-checkpoints" / generation
        else:
            checkpoint = checkpoint_location
            generation = checkpoint.name
        if not re.fullmatch(r"[0-9]+-[0-9a-f]{32}", generation):
            raise ValueError("Invalid source checkpoint generation")
        state = json.loads(checkpoint.joinpath("state.json").read_text(encoding="utf-8"))
        config = json.loads(checkpoint.joinpath("config.json").read_text(encoding="utf-8"))
        audit = [json.loads(row) for row in checkpoint.joinpath("actor_core.jsonl").read_text().splitlines()]
        switch = config["steps_per_task"]
        tasks = config.get("task_list") or (CW10_TASKS if config.get("tasks") == "CW10" else ())
        if (config.get("feedback_arm") != "update" or config.get("core_step_scale", 1) != 1 or "anchor_mode" in config
                or state["step"] != int(generation.split("-", 1)[0]) or len(tasks) < 2
                or not state["actor_core_trainable"]):
            raise ValueError("The source must use unprotected, trainable feedback")

        expected_audit = [(0, "start"), (0, "end")]
        anchor_source, anchor_generation = source.name, generation
        extra_provenance = {}
        if checkpoint_location is not None:
            origin = json.loads(source.joinpath("fork.json").read_bytes())
            saved_curve = checkpoint.joinpath("progress.tsv").read_bytes()
            if (freeze or not switch < state["step"] < 2 * switch or len(tasks) != 2
                    or state["step"] % config["log_every"] or origin["shared_steps"] != switch
                    or not source.joinpath("status.txt").is_file()
                    or json.loads(unique_log(source, "config.json").read_bytes()) != config
                    or not unique_log(source, "progress.tsv").read_bytes().startswith(saved_curve)
                    or len(saved_curve.splitlines()) != state["step"] // config["log_every"] + 1
                    or origin["actor_core_sha256"] != audit[1]["sha256"]):
                raise ValueError("The snapshot does not match a completed source in the second task")
            expected_audit.append((1, "start"))
            anchor_source, anchor_generation = origin["source"], origin["source_generation"]
            names = ("weights.index", "weights.data-00000-of-00001", "replay.npz", "state.json")
            extra_provenance["mid_task_sha256"] = {
                name: hashlib.sha256(checkpoint.joinpath(name).read_bytes()).hexdigest() for name in names
            }
        elif state["step"] != switch:
            raise ValueError("The source must stop at the end of its first task")
        if [(row["task"], row["event"]) for row in audit] != expected_audit:
            raise ValueError("The Actor audit does not match the checkpoint's training phase")
        if config.get("tasks") == "CW10":
            extra_provenance["checkpoint_sha256"] = {
                name: file_sha256(checkpoint / name) for name in FORMAL_FORK_FILES
            }

        if freeze:
            change = dict(feedback_arm="frozen")
        elif anchor_mode is None:
            change = {} if scale == 1 else dict(core_step_scale=scale)
        else:
            metadata = json.loads(anchor_data.with_suffix(".json").read_text(encoding="utf-8"))
            digest = hashlib.sha256(anchor_data.read_bytes()).hexdigest()
            actor_source = metadata["source"]
            if (not metadata["passes_support"] or metadata["dataset_sha256"] != digest
                    or actor_source["run"] != anchor_source
                    or actor_source["checkpoint"] != f"training-checkpoints/{anchor_generation}/weights"):
                raise ValueError("Anchor data must pass the support gate and come from this exact checkpoint")
            change = dict(anchor_mode=anchor_mode, anchor_sha256=digest, anchor_weight=0.5)
        if anchor_step_projection:
            change["anchor_step_projection"] = True
        config.update(change)
        with tempfile.TemporaryDirectory(prefix=".cw-fork-", dir=child.parent) as directory:
            staged = Path(directory) / child.name
            dest = staged / "training-checkpoints" / generation
            shutil.copytree(checkpoint, dest)
            if "checkpoint_sha256" in extra_provenance and any(
                file_sha256(dest / name) != digest
                for name, digest in extra_provenance["checkpoint_sha256"].items()
            ):
                raise ValueError("The copied CW10 checkpoint differs from its source")
            dest.joinpath("config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            dest.parent.joinpath("latest").write_text(generation + "\n", encoding="ascii")
            provenance = dict(source=source.name, source_generation=generation, shared_steps=state["step"],
                              actor_core_sha256=audit[1]["sha256"], **extra_provenance, **change)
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
    mode.add_argument("--anchor-mode", choices=("sensitive", "matched", "directional", "direction-shuffled",
                                                "mean-only"))
    parser.add_argument("--anchor-data", type=Path)
    parser.add_argument("--anchor-step-projection", action="store_true")
    parser.add_argument("--from-checkpoint", type=Path, help="saved second-task generation of the source run")
    args = parser.parse_args()
    for name in (args.source_run, args.child_run):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            parser.error("invalid run identifier")
    if args.core_step_scale is not None and not 0 < args.core_step_scale <= 1:
        parser.error("the forked scale must be in (0, 1]")
    if bool(args.anchor_mode) != bool(args.anchor_data):
        parser.error("anchor mode and data must be specified together")
    if args.anchor_step_projection and args.anchor_mode is None:
        parser.error("step projection requires an anchor arm")
    child = Path("runs") / args.child_run
    if child.exists():
        parser.error("the child run already exists")
    print(json.dumps(fork(Path("runs") / args.source_run, child, args.core_step_scale, args.freeze_core,
                          args.anchor_mode, args.anchor_data, args.anchor_step_projection, args.from_checkpoint), indent=2))


if __name__ == "__main__":
    main()
