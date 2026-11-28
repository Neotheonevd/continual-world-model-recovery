"""Choose a shared-start pair with similar terminal angles for illustration."""

from pathlib import Path
import sys

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import balance
from run import write_json


def main():
    best = None
    torch.set_num_threads(2)
    for cue in balance.CONFIG["old_regimes"]:
        seed = 215994 + int(1000 * cue)
        paths, controls, _, _ = balance.sample("inverted_pendulum", 12, 512, 8, cue, seed, "cpu")
        angle = paths[..., 1]
        last = angle[..., -1]
        crossing = angle[..., 1:].abs().amax(-1) > 0.20
        recovered = crossing & (last.abs() <= 0.20)
        intact = ~crossing
        admissible = recovered[:, :, None] & intact[:, None, :]
        delta = (last[:, :, None] - last[:, None, :]).abs()
        scores = delta.masked_fill(~admissible, torch.inf)
        idx = int(scores.argmin())
        group, left, right = idx // 64, idx // 8 % 8, idx % 8
        error = scores[group, left, right].item()
        if not torch.isfinite(scores[group, left, right]).item() or (best and error >= best["terminal_difference"]):
            continue
        best = {"seed": seed, "cue": cue, "group": group, "count": 512, "branches": 8,
                "timestep_seconds": 0.04, "threshold_radians": 0.20, "start_state": paths[group, left, 0].tolist(),
                "crossed_action": controls[group, left, :, 0].tolist(),
                "safe_action": controls[group, right, :, 0].tolist(),
                "crossed_angle": angle[group, left].tolist(), "safe_angle": angle[group, right].tolist(),
                "terminal_difference": error}
    if best is None:
        raise RuntimeError("No shared-start pair found")
    target = Path("exports/illustration")
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "terminal_example.json", best)


if __name__ == "__main__":
    main()
