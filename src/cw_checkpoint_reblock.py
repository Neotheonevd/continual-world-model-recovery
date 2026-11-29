"""Fork an official SAC checkpoint with a different XLA call grouping."""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_run")
    parser.add_argument("destination_run")
    args = parser.parse_args()
    for name in (args.source_run, args.destination_run):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            parser.error("invalid run identifier")

    source, child = (Path("runs") / name for name in (args.source_run, args.destination_run))
    if child.exists():
        parser.error("destination run already exists")
    checkpoint_root = source / "training-checkpoints"
    generation = checkpoint_root.joinpath("latest").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9]+-[0-9a-f]{32}", generation):
        raise ValueError("Invalid source checkpoint generation")
    checkpoint = checkpoint_root / generation
    config = json.loads(checkpoint.joinpath("config.json").read_text(encoding="utf-8"))
    state = json.loads(checkpoint.joinpath("state.json").read_text(encoding="utf-8"))
    if (state["learner"] != "xla" or state.get("update_block", 1) != 1 or config["cl_method"] is not None
            or "feedback_arm" in config or config.get("use_popart")):
        raise ValueError("This migration requires the validated ungrouped plain SAC learner")

    record = dict(source=source.name, generation=generation, step=state["step"], old_size=1, new_size=50)
    with tempfile.TemporaryDirectory(prefix=".cw-reblock-", dir=child.parent) as directory:
        staged = Path(directory) / child.name
        target = staged / "training-checkpoints" / generation
        shutil.copytree(checkpoint, target)
        state["update_block"] = 50
        target.joinpath("state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        target.parent.joinpath("latest").write_text(generation + "\n", encoding="ascii")
        staged.joinpath("migration.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        staged.rename(child)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
