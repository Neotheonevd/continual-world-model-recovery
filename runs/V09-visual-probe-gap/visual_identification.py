"""Measure visually indistinguishable histories with different future outcomes."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

import balance
import visual_data as vd
import visual_pilot as vp
from run import write_json


SEEDS = (773, 787, 797, 809, 811, 821)
GAINS = (0.54, 1.46)


def observe(n, seed, excite, eye, device):
    rng = np.random.default_rng(seed)
    start = vd.start("inverted_pendulum", rng, n)
    prefix = rng.uniform(-1, 1, size=(n, vd.HISTORY)) if excite else np.zeros((n, vd.HISTORY))
    action = rng.uniform(-1, 1, size=(n, 12))
    views = np.empty((2, n, vd.HISTORY + 1, 4), dtype=np.float32)
    truth = np.empty((2, n, 12, 4), dtype=np.float32)
    env = balance.create()
    try:
        for g, factor in enumerate(GAINS):
            env.model.actuator_gear[:, 0] = 100 * factor
            for i, state in enumerate(start):
                balance.load(env, state)
                views[g, i, 0] = state
                for j, ctrl in enumerate(prefix[i], start=1):
                    views[g, i, j] = balance.simulate(env, np.array([ctrl]))
                for j, ctrl in enumerate(action[i]):
                    truth[g, i, j] = balance.simulate(env, np.array([ctrl]))
    finally:
        env.close()
    image_obs = vd.encode(views, eye, "inverted_pendulum", device)
    args = torch.as_tensor(prefix[None, ..., None], device=device, dtype=torch.float32).expand(2, -1, -1, -1)
    out = {"history": vd.context(image_obs, args, "history").cpu().numpy(),
           "no_actions": vd.context(image_obs, args, "no_actions").cpu().numpy(),
           "last_frame": image_obs[..., -1, :].cpu().numpy(),
           "motion_last_two": vd.features(image_obs)[..., -1, :].cpu().numpy()}
    delta = image_obs[..., 1:, 1] - image_obs[..., :-1, 1]
    pulse = 0.5 * (args[..., 1:, 0] + args[..., :-1, 0])
    pulse = pulse - pulse.mean(dim=-1, keepdim=True)
    dd = delta[..., 1:] - delta[..., :-1]
    output = (pulse * dd).sum(-1) / (0.03 + pulse.square().sum(-1))
    out["response"] = output[..., None].cpu().numpy()
    risk = (np.abs(truth[..., 1]) > 0.20).any(axis=-1)
    eligible = (np.abs(views[..., 1]) <= 0.20).all(axis=-1).all(axis=0)
    probability = float((risk[0, eligible] != risk[1, eligible]).mean()) if eligible.any() else None
    return out, {"same_observed": float((image_obs[0] == image_obs[1]).all(dim=(-2, -1)).float().mean()),
                 "eligible_pairs": int(eligible.sum()), "failure_label_disagreement": probability,
                 "path_angle_mean_difference": float(np.abs(truth[1, :, :, 1] - truth[0, :, :, 1]).mean())}


def accuracy(train, test):
    n, f = train.shape[-2:]
    x = train.reshape(-1, f).astype(np.float64)
    q = test.reshape(-1, f).astype(np.float64)
    center = x.mean(0)
    normal = x.std(0).clip(1e-5)
    x = (x - center) / normal
    q = (q - center) / normal
    y = np.repeat([0., 1.], n) - 0.5
    w = np.linalg.solve(x.T @ x + 0.5 * np.eye(f), x.T @ y)
    marker = np.repeat([False, True], test.shape[-2])
    preferred = (q @ w) >= 0
    return float((preferred == marker).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eye", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = args.device
    eye = vd.Eye().to(device)
    eye.load_state_dict(torch.load(args.eye, weights_only=True, map_location=device))
    eye.requires_grad_(False).eval()
    root = Path("runs/V03-hidden-identification")
    root.mkdir(parents=True, exist_ok=False)
    hashes = vp.save_sources(root, ("visual_identification.py", "visual_data.py", "visual_pilot.py",
                                    "balance.py", "cartpole.py", "run.py", "propagation.py",
                                    "adaptation.py", "protection.py"), "configs/visual_identification.md")
    for seed in SEEDS:
        output = root / str(seed)
        output.mkdir()
        write_json(output / "config.json", {"seed": seed, "gains": GAINS, "pairs_per_split": 512,
                                            "eye": str(args.eye), "device": device})
        meta = vp.metadata(hashes, device)
        write_json(output / "metadata.json", meta)
        try:
            started = time.perf_counter()
            details = {}
            for excited in (False, True):
                first, _ = observe(512, 49109 * seed + 11, excited, eye, device)
                test, metrics = observe(512, 71119 * seed + 19, excited, eye, device)
                metrics["precision"] = {k: accuracy(v, test[k]) for k, v in first.items()}
                details["excitation" if excited else "zero"] = metrics
            details["seconds"] = time.perf_counter() - started
            write_json(output / "metrics.json", details)
            meta["status"] = "ok"
            print(seed, details, flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(output / "metadata.json", meta)


if __name__ == "__main__":
    main()
