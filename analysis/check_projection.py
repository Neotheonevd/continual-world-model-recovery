"""Check equivalence of the two numerical implementations using feasible systems."""

import importlib.util
from pathlib import Path
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protection import project


def run():
    source = ROOT / "runs" / "C03-adaptation" / "protection.py"
    spec = importlib.util.spec_from_file_location("reference_projection", source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    torch.set_num_threads(1)
    times = [0.0, 0.0]
    max_delta, max_residual_delta = 0.0, 0.0
    for trial in range(12):
        rng = torch.Generator().manual_seed(trial * 219 + 17)
        width = 30 if trial < 6 else 70404
        rows = torch.randn(13, width, generator=rng)
        rows[:5] += 2.0 * rows[5]
        if trial % 5 == 0:
            rows[-1] = 0
        unit = torch.randn(width, generator=rng)
        lower = (rows @ unit) - torch.rand(13, generator=rng)
        proposed = unit + torch.randn(width, generator=rng)
        values = []
        for index, solver in enumerate((reference.project, project)):
            start = time.perf_counter()
            values.append(solver(proposed, rows, lower))
            times[index] += time.perf_counter() - start
        max_delta = max(max_delta, float((values[0][0] - values[1][0]).abs().max()))
        max_residual_delta = max(max_residual_delta, abs(values[0][1] - values[1][1]))
    print({"systems": 12, "max_abs_parameter_difference": max_delta,
           "max_abs_residual_difference": max_residual_delta, "seconds": times})
    if max_delta > 1e-6 or max_residual_delta > 1e-8:
        raise SystemExit("The optimized solver differs beyond numerical tolerance")


if __name__ == "__main__":
    run()
