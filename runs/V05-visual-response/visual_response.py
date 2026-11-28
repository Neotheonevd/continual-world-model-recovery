"""Separate causal action response from a convenient but misaligned history feature."""

import argparse
from datetime import datetime, timezone
import itertools
from pathlib import Path
import time

import torch

import visual_continual as vc
import visual_data as vd
import visual_pilot as vp
from run import write_json


SEEDS = (883, 887, 907, 911)
STRATEGIES = ("history", "response", "misaligned")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eye", required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    device = args.device
    torch.set_num_threads(2)
    root = Path("runs/V05-visual-response")
    root.mkdir(parents=True, exist_ok=False)
    hashes = vp.save_sources(root, ("visual_response.py", "visual_continual.py", "visual_data.py",
                                    "visual_pilot.py", "balance.py", "cartpole.py", "continual.py",
                                    "propagation.py", "protection.py", "run.py", "adaptation.py"),
                            "configs/visual_response.md")
    eye = vd.Eye().to(device)
    eye.load_state_dict(torch.load(args.eye, weights_only=True, map_location=device))
    eye.requires_grad_(False).eval()
    config = {**vc.SETTINGS, "mpc_horizon": 12}
    for family, seed in itertools.product(vp.FAMILIES, SEEDS):
        folder = root / f"{family}-{seed}"
        folder.mkdir()
        meta = vp.metadata(hashes, device)
        write_json(folder / "config.json", {**config, "seed": seed, "family": family,
                                            "eye": str(args.eye), "device": device,
                                            "strategies": STRATEGIES, "cue_provided": False})
        write_json(folder / "metadata.json", meta)
        try:
            start = time.perf_counter()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            data = vc.prepare_shared(family, seed, eye, device, config)
            measured = {}
            for strategy in STRATEGIES:
                methods = (*vc.METHODS["confirm"], "mir") if strategy != "misaligned" else ("ft", "scale", "viability")
                measured[strategy] = vc.trial(family, seed, eye, device, config, strategy, methods, shared=data)
            results = {k: {m: [round(r["failure"], 4), round(r.get("mean_new_mse", 0), 6)]
                           for m, r in v["methods"].items()} for k, v in measured.items()}
            write_json(folder / "metrics.json", {"strategies": measured,
                                                  "seconds": time.perf_counter() - start})
            meta["status"] = "ok"
            print(folder.name, results, "wall", round(time.perf_counter() - start, 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(folder / "metadata.json", meta)


if __name__ == "__main__":
    main()
