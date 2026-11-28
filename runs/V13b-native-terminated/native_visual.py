"""Use the stock MuJoCo camera instead of the marker renderer."""

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from torch import nn

import balance
import visual_continual as vc
import visual_pilot as vp
from run import write_json


class Camera:
    def __init__(self):
        self.model = balance.create()
        self.data = self.model.data
        self.engine = self.model.model
        self.view = mujoco.MjvCamera()
        self.view.lookat[:] = (0, 0, 0.34)
        self.view.distance = 2.55
        self.view.azimuth = 90
        self.view.elevation = -11
        self.render = mujoco.Renderer(self.engine, width=64, height=64)

    def image(self, pose):
        self.data.qpos[:] = pose
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.engine, self.data)
        self.render.update_scene(self.data, self.view)
        return self.render.render().copy()

    def close(self):
        self.render.close()
        self.model.close()


class NativeEye(nn.Module):
    def __init__(self, camera, device):
        super().__init__()
        self.camera = camera
        self.device_name = device
        self.cache = OrderedDict()
        self.net = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.SiLU(),
                                 nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(32, 48, 3, 2, 1), nn.SiLU(),
                                 nn.Flatten(), nn.Linear(3072, 128), nn.SiLU(),
                                 nn.Linear(128, 2))

    def forward(self, frame):
        return self.net(frame)

    @torch.no_grad()
    def encode_pose(self, q):
        pose = np.ascontiguousarray(q[..., :2], dtype=np.float32).reshape(-1, 2)
        all_outputs = []
        for offset in range(0, len(pose), 256):
            chunk = pose[offset: offset + 256]
            keys = [r.tobytes() for r in chunk]
            missing = {}
            for key, row in zip(keys, chunk):
                if key not in self.cache and key not in missing:
                    missing[key] = row
            if missing:
                frames = np.stack([self.camera.image(p) for p in missing.values()])
                x = torch.as_tensor(frames, device=self.device_name).permute(0, 3, 1, 2).float() / 255
                pred = (self(x) / x.new_tensor([1.0, 4.0])).cpu().numpy()
                self.cache.update(zip(missing, pred))
            all_outputs.extend(self.cache[k] for k in keys)
            while len(self.cache) > 10_000:
                self.cache.popitem(last=False)
        return torch.as_tensor(np.stack(all_outputs), device=self.device_name).reshape(*q.shape[:-1], 2)


def make_images(camera, n, seed, wide):
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-1.0, 1.0, n)
    angles = rng.uniform(-0.31, 0.31, n)
    if wide:
        mask = rng.random(n) < 0.4
        angles[mask] = rng.uniform(-1.54, 1.54, mask.sum())
    coords = np.stack((positions, angles), axis=-1).astype(np.float32)
    images = np.stack([camera.image(q) for q in coords])
    return images, coords


def fit_eye(camera, device, seed):
    render_start = time.perf_counter()
    train, labels = make_images(camera, 7200, seed, True)
    test, target = make_images(camera, 1536, seed + 1, False)
    elapsed_render = time.perf_counter() - render_start
    torch.manual_seed(seed + 2)
    eye = NativeEye(camera, device).to(device)
    x = torch.from_numpy(train).to(device).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(labels).to(device) * torch.tensor([1.0, 4.0], device=device)
    dev = torch.from_numpy(test).to(device).permute(0, 3, 1, 2)
    real = torch.from_numpy(target).to(device)
    optimizer = torch.optim.AdamW(eye.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1600)
    fitting = time.perf_counter()
    for _ in range(1600):
        ids = torch.randint(0, len(x), (96,), device=device)
        images = x[ids].float() / 255
        label = y[ids]
        optimizer.zero_grad(set_to_none=True)
        loss = ((eye(images) - label).square() * (1 + (label[:, 1:2].abs() < 1.2))).mean()
        loss.backward()
        optimizer.step()
        schedule.step()
    eye.requires_grad_(False).eval()
    with torch.no_grad():
        estimate = torch.cat([eye(s.float() / 255) for s in dev.split(256)]) / y.new_tensor([1, 4])
        delta = (estimate - real).abs().mean(0)
    return eye, {"render_seconds": elapsed_render, "calibration_frames": len(x) + len(dev),
                 "fit_seconds": time.perf_counter() - fitting, "angle_mae_rad": delta[1].item(),
                 "position_mae": delta[0].item()}


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", default="V04-native-rgb")
    parser.add_argument("--eye", type=Path)
    parser.add_argument("--profile", choices=("pilot", "confirm"), default="pilot")
    parser.add_argument("--stability-pilot", action="store_true")
    parser.add_argument("--bounded-pilot", action="store_true")
    parser.add_argument("--absorbing-pilot", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = "cuda"
    root = Path("runs") / args.id
    root.mkdir(parents=True, exist_ok=False)
    config_name = ("native_visual_absorbing.md" if args.absorbing_pilot else
                   "native_visual_bounded.md" if args.bounded_pilot else
                   "native_visual_stability.md" if args.stability_pilot else "native_visual.md")
    hashes = vp.save_sources(root, ("native_visual.py", "visual_continual.py", "visual_pilot.py",
                                    "visual_data.py", "balance.py", "cartpole.py", "continual.py",
                                    "propagation.py", "protection.py", "run.py", "adaptation.py"),
                            "configs/" + config_name)
    camera = Camera()
    try:
        if args.eye is None:
            eye, info = fit_eye(camera, device, 88117)
            torch.save(eye.state_dict(), root / "eye.pt")
            write_json(root / "eye_metrics.json", info)
            print("eye", info, flush=True)
            if info["angle_mae_rad"] > 0.025:
                raise ValueError("Native eye did not pass angle calibration gate")
        else:
            eye = NativeEye(camera, device).to(device)
            eye.load_state_dict(torch.load(args.eye, weights_only=True, map_location=device))
            eye.requires_grad_(False).eval()
        params = {**vc.SETTINGS, "obs_mode": "native", "warm_steps": 96}
        if args.absorbing_pilot:
            params.update(lr=0.02, max_step_norm=0.05, absorbing=True)
            seeds = (827, 1171, 1181, 1187)
        elif args.bounded_pilot:
            params.update(lr=0.02, max_step_norm=0.05)
            seeds = (827, 829, 1049, 1051)
        elif args.stability_pilot:
            params["lr"] = 0.02
            seeds = (827, 829, 1049, 1051)
        else:
            seeds = (827, 829) if args.profile == "pilot" else (839, 853, 857, 859, 863, 877)
        for seed in args.seeds or seeds:
            part = root / f"inverted_pendulum-{seed}"
            part.mkdir()
            write_json(part / "config.json", {**params, "seed": seed, "family": "inverted_pendulum",
                                              "cue_provided": False, "phases": vc.PHASES,
                                              "eye": str(args.eye or root / "eye.pt")})
            meta = vp.metadata(hashes, device)
            write_json(part / "metadata.json", meta)
            try:
                torch.cuda.reset_peak_memory_stats()
                if args.profile == "pilot":
                    baseline = vp.control(None, None, eye, "inverted_pendulum", vc.PHASES[:2],
                                          seed * 997 + 113, "history", device, params,
                                          random=True, mode="native")
                else:
                    baseline = None
                measured = vc.trial("inverted_pendulum", seed, eye, device, params, "history",
                                    vc.METHODS["confirm"])
                if baseline is not None:
                    measured["random"] = baseline
                write_json(part / "metrics.json", measured)
                meta["status"] = "ok"
                print(seed, {k: [round(v["failure"], 4), v.get("mean_new_mse")]
                             for k, v in measured["methods"].items()},
                      "seconds", round(measured["seconds"], 2), flush=True)
            except Exception as exc:
                meta.update(status="error", error=repr(exc))
                raise
            finally:
                meta["ended"] = datetime.now(timezone.utc).isoformat()
                write_json(part / "metadata.json", meta)
    finally:
        camera.close()


if __name__ == "__main__":
    run()
