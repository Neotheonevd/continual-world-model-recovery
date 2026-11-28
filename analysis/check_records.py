"""Verify run completion, stored source hashes, and raw metric availability."""

import collections
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / "runs"
    totals = {}
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        statuses = collections.Counter()
        for metadata in sorted(directory.glob("*/metadata.json")):
            data = json.loads(metadata.read_text())
            hashes = data.get("sources", {})
            if "source_sha256" in data:
                hashes["source.py"] = data["source_sha256"]
            if "simulator_sha256" in data:
                hashes["simulator.py"] = data["simulator_sha256"]
            assert hashes, metadata
            for name, expected in hashes.items():
                assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected, metadata
            assert (metadata.parent / "config.json").is_file(), metadata
            if data["status"] == "ok":
                assert (metadata.parent / "metrics.json").is_file(), metadata
            stopped = directory / "stopped-at.txt"
            status = "interrupted" if stopped.exists() and data["status"] == "running" else data["status"]
            statuses[status] += 1
        assert (directory / "plan.md").is_file(), directory
        totals[directory.name] = dict(statuses)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
