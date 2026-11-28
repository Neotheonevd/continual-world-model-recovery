"""Continual visual dynamics with a fixed-size ridge sufficient statistic."""

import argparse
from datetime import datetime, timezone
import itertools
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from propagation import batch_data
from run import write_json
import visual_continual as vc
import visual_data as vd
import visual_pilot as vp


RANDOM_FEATURES = 40
RIDGE = 0.1
INPUT = 4 + 2 + 3 * vd.HISTORY + 1
FEATURES = INPUT + RANDOM_FEATURES + 1


class FixedWorld(nn.Module):
    def __init__(self, device, seed):
        super().__init__()
        generator = torch.Generator(device=device).manual_seed(seed)
        self.register_buffer("weight", torch.randn(INPUT, RANDOM_FEATURES, generator=generator, device=device))
        self.weight.mul_(0.8 / INPUT ** 0.5)
        self.register_buffer("bias", 2 * torch.rand(RANDOM_FEATURES, generator=generator, device=device) - 1)
        self.register_buffer("predictor", torch.zeros(FEATURES, 4, device=device))

    def features(self, state, action, context):
        inputs = torch.cat((state, action, context), dim=-1)
        alternate = torch.tanh(inputs @ self.weight + self.bias)
        return torch.cat((inputs, alternate, torch.ones_like(inputs[..., :1])), dim=-1)

    def forward(self, state, action, context):
        return state + self.features(state, action, context) @ self.predictor


def trial(family, seed, eye, device, cfg):
    started = time.perf_counter()
    train, _, test = vc.prepare_shared(family, seed, eye, device, cfg)
    train = [vd.materialize(rows, "history") for rows in train]
    test = [vd.materialize(rows, "history") for rows in test]
    model = FixedWorld(device, seed * 317 + 73)
    normal = RIDGE * torch.eye(FEATURES, device=device, dtype=torch.float64)
    target = torch.zeros((FEATURES, 4), device=device, dtype=torch.float64)
    memory = sum(x.numel() * x.element_size() for x in (normal, target, *model.buffers()))
    if memory > cfg["memory_budget"]:
        raise ValueError("FTL exceeds the registered retention budget")
    stages, warm = [], None
    for stage, batch in enumerate(train):
        x, action, context, y = batch_data(batch, 0, len(batch[0]))
        design = model.features(x, action, context).reshape(-1, FEATURES).double()
        residual = (y - x).reshape(-1, 4).double()
        normal.addmm_(design.T, design)
        target.addmm_(design.T, residual)
        model.predictor.copy_(torch.linalg.solve(normal, target).float())
        if stage == 1:
            warm = vp.control(model, {}, eye, family, vc.PHASES[:2], seed * 997 + 113,
                              "history", device, cfg)
        if stage >= 2:
            stages.append({"phase": stage, "new_mse": vp.regression_mse(model, {}, test[stage]),
                           "old_mse": float(np.mean([vp.regression_mse(model, {}, rows)
                                                     for rows in test[:stage]])), "memory_bytes": memory})
    previous = tuple(cue for cue in dict.fromkeys(vc.PHASES[:-1]) if cue != vc.PHASES[-1])
    mpc = vp.control(model, {}, eye, family, previous, seed * 997 + 317, "history", device, cfg)
    return {"methods": {"nominal": warm,
                        "ftl": {"stages": stages, "failure": mpc["failure"], "closed_loop": mpc,
                                "mean_new_mse": float(np.mean([s["new_mse"] for s in stages]))}},
            "seconds": time.perf_counter() - started, "persistent_bytes": memory,
            "peak_cuda_allocated": torch.cuda.max_memory_allocated() if device == "cuda" else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eye", required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("runs/V08-visual-ftl")
    root.mkdir(parents=True, exist_ok=False)
    files = ("visual_ftl.py", "visual_continual.py", "visual_pilot.py", "visual_data.py", "balance.py",
             "cartpole.py", "continual.py", "propagation.py", "protection.py", "run.py", "adaptation.py")
    hashes = vp.save_sources(root, files, "configs/visual_ftl.md")
    model = vd.Eye().to(args.device)
    model.load_state_dict(torch.load(args.eye, weights_only=True, map_location=args.device))
    model.requires_grad_(False).eval()
    for family, seed in itertools.product(vp.FAMILIES, vc.SEEDS["confirm"]):
        part = root / f"{family}-{seed}"
        part.mkdir()
        write_json(part / "config.json", {**vc.SETTINGS, "seed": seed, "family": family,
                                         "eye": str(args.eye), "features": FEATURES, "ridge": RIDGE,
                                         "cue_provided": False, "phases": vc.PHASES, "device": args.device})
        meta = vp.metadata(hashes, args.device)
        write_json(part / "metadata.json", meta)
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            record = trial(family, seed, model, args.device, vc.SETTINGS)
            write_json(part / "metrics.json", record)
            meta["status"] = "ok"
            ftl = record["methods"]["ftl"]
            print(part.name, round(ftl["failure"], 4), round(ftl["mean_new_mse"], 7),
                  round(record["seconds"], 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
