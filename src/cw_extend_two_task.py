"""Resume a completed short pilot into a longer second task via its durable state."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from cw_metrics import unique_log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--last-task-steps", type=int, required=True)
    args = parser.parse_args()
    source, destination = args.source, args.destination
    parent = source / "training-checkpoints"
    generation = parent.joinpath("latest").read_text().strip()
    checkpoint = parent / generation
    config = json.loads(unique_log(source, "config.json").read_bytes())
    state = json.loads(checkpoint.joinpath("state.json").read_bytes())
    switch, cadence = config["steps_per_task"], config["log_every"]
    expected = switch * 2
    if (source.joinpath("status.txt").read_text().strip() != "complete" or destination.exists()
            or len(config["task_list"]) != 2 or "last_task_steps" in config or config.get("cl_method")
            or not switch < state["step"] == expected - state["cadence"]
            or args.last_task_steps <= switch or args.last_task_steps % state["cadence"]):
        raise ValueError("Require a completed two-task learner with an aligned, longer second task")
    official = unique_log(source, "progress.tsv").read_bytes()
    saved = checkpoint.joinpath("progress.tsv").read_bytes()
    if (json.loads(checkpoint.joinpath("config.json").read_bytes()) != config or not official.startswith(saved)
            or len(official.splitlines()) != expected // cadence + 1
            or len(saved.splitlines()) != state["step"] // cadence + 1):
        raise ValueError("The durable snapshot does not match the completed pilot")

    names = ("weights.index", "weights.data-00000-of-00001", "replay.npz", "state.json")
    hashes = {}
    for name in names:
        with checkpoint.joinpath(name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    config["last_task_steps"] = args.last_task_steps
    proof = dict(source=source.name, generation=generation, prefix_steps=state["step"], first_task_steps=switch,
                 last_task_steps=args.last_task_steps, snapshot_sha256=hashes,
                 previous_curve_sha256=hashlib.sha256(official).hexdigest())
    with tempfile.TemporaryDirectory(prefix=".cw-extend-", dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        copied = staged / "training-checkpoints" / generation
        shutil.copytree(checkpoint, copied)
        copied.joinpath("config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        copied.parent.joinpath("latest").write_text(generation + "\n", encoding="ascii")
        if source.joinpath("fork.json").exists():
            shutil.copyfile(source / "fork.json", staged / "fork.json")
        staged.joinpath("budget_extension.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
        staged.rename(destination)
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
