"""Measure when terminal-state costs miss a true trajectory boundary crossing."""

from datetime import datetime, timezone
import hashlib
import itertools
from pathlib import Path
import sys

import gymnasium
import mujoco
import torch

import balance
import cartpole
from run import write_json


SEEDS = [593, 599, 601, 607, 613, 617, 619, 631]
HORIZONS = (6, 12, 24)
COUNT = 224
BRANCHES = 4


def measure(source, family, seed):
    all_paths = []
    for idx, cue in enumerate(source.CONFIG["old_regimes"]):
        state, _, _, _ = source.sample(family, max(HORIZONS), COUNT, BRANCHES, cue,
                                       10007 * seed + 31 * idx, "cpu")
        violation = (state[..., 1] / 0.20).abs() if source is balance else cartpole.violation(state)
        all_paths.append(violation)
    joining = torch.cat(all_paths).flatten(0, 1)
    out = {}
    for h in HORIZONS:
        past = joining[:, 1:h + 1]
        encountered = past.max(dim=-1).values > 1
        terminal_ok = past[:, -1] <= 1
        errors = (encountered & terminal_ok).sum().item()
        out[str(h)] = {"n": len(past), "crossed": int(encountered.sum()),
                       "terminal_safe": int(terminal_ok.sum()), "missed": errors}
    return out


def main():
    torch.set_num_threads(2)
    root = Path("runs/C14-false-terminal")
    root.mkdir(parents=True, exist_ok=False)
    files = {name: Path(__file__).with_name(name).read_bytes() for name in (
        "false_terminal.py", "balance.py", "cartpole.py", "adaptation.py",
        "propagation.py", "protection.py", "run.py")}
    for name, content in files.items():
        (root / name).write_bytes(content)
    (root / "plan.md").write_bytes(Path("configs/false_terminal.md").read_bytes())
    for (family, source), seed in itertools.product(
            (("inverted_pendulum", balance), ("cartpole", cartpole)), SEEDS):
        folder = root / f"{family}-{seed}"
        folder.mkdir()
        write_json(folder / "config.json", {"family": family, "seed": seed, "horizons": HORIZONS,
                                           "count": COUNT, "branches": BRANCHES, "device": "cpu",
                                           "old_regimes": source.CONFIG["old_regimes"]})
        meta = {"status": "running", "command": sys.argv, "gymnasium": gymnasium.__version__,
                "mujoco": mujoco.__version__, "torch": torch.__version__,
                "sources": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                "started": datetime.now(timezone.utc).isoformat()}
        write_json(folder / "metadata.json", meta)
        try:
            result = measure(source, family, seed)
            write_json(folder / "metrics.json", result)
            meta["status"] = "ok"
            print(folder.name, result, flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(folder / "metadata.json", meta)


if __name__ == "__main__":
    main()
