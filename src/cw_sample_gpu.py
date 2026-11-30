"""Record process-level GPU memory for formal CW10 training runs on Linux."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import time


def samples(runs):
    query = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=8,
    )
    for row in csv.reader(query.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 2:
            continue
        pid, memory = row
        if not pid.isdecimal() or not memory.isdecimal():
            continue
        try:
            directory = (Path("/proc") / pid / "cwd").readlink()
        except FileNotFoundError:
            continue
        if directory.parent == runs and re.fullmatch(
            r"CW10r-grouped-(perfect-memory|feedback-(prefix|update|frozen))-s[0-4]", directory.name
        ):
            yield directory.name, int(pid), int(memory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--idle-limit", type=float, default=180)
    args = parser.parse_args()
    if args.interval <= 0 or args.idle_limit < args.interval:
        parser.error("Choose positive sampling and idle intervals")
    runs = Path("runs").resolve()
    fresh = not args.output.exists()
    with args.output.open("a", encoding="utf-8", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        if fresh:
            writer.writerow(("utc", "run", "pid", "gpu_memory_mib"))
        last_observed = time.monotonic()
        while time.monotonic() - last_observed < args.idle_limit:
            try:
                rows = list(samples(runs))
            except (subprocess.SubprocessError, OSError) as error:
                print(f"GPU observation failed: {error}", flush=True)
            else:
                stamp = datetime.now(timezone.utc).isoformat()
                writer.writerows((stamp, *row) for row in rows)
                if rows:
                    last_observed = time.monotonic()
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
