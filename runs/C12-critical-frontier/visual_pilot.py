"""Build a compact RGB-only world model and check observability and control."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

import balance
import cartpole
import visual_data as data
from propagation import batch_data, step
from run import write_json


FAMILIES = ("inverted_pendulum", "cartpole")
OLD = (-0.72, -0.22)
FUTURE = (0.47, 0.92)
CFG = {
    "width": 128, "batch": 24, "warm_steps": 160, "horizon": 12, "lr": 0.095,
    "mpc_horizon": 10, "mpc_candidates": 48, "mpc_iterations": 2,
    "mpc_steps": 24, "mpc_trials_per_regime": 64, "new_steps": 20,
}


class VisualStep(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(data.HISTORY * 3 + 1, 48), nn.SiLU(), nn.Linear(48, 12))
        self.core = nn.Sequential(nn.Linear(18, width), nn.SiLU(), nn.Linear(width, width),
                                  nn.SiLU(), nn.Linear(width, 4))

    def forward(self, state, action, context):
        ctx = self.context(context)
        return state + self.core(torch.cat((state, action, ctx), dim=-1))


def risks(family, state):
    angle = state[..., 1] / 4.0
    if family == "inverted_pendulum":
        return (angle / 0.20).square()
    return torch.maximum((angle / cartpole.ANGLE).square(),
                         (state[..., 0] * 2.0 / cartpole.POSITION).square())


def path_risk(family, states):
    return torch.logsumexp(risks(family, states) * 20.0, dim=-1) / 20.0


def endpoint(family, state, _goal):
    return risks(family, state) + 0.015 * state[..., 2:].square().sum(-1)


def path_cost(family, states):
    return path_risk(family, states) + 0.17 * endpoint(family, states[..., -1, :], None)


def dry_starts(family, regimes, count, seed):
    rng = np.random.default_rng(seed)
    ports, history, controls, cues = [], [], [], []
    attempts = 0
    for cue in regimes:
        done = 0
        while done < count:
            attempts += 1
            if attempts > len(regimes) * count * 8:
                raise RuntimeError("Unable to form enough healthy histories")
            init = data.start(family, rng, 1)[0]
            action = data.actions(family, rng, (data.HISTORY,))
            env = data.make_env(family, cue)
            data.restore(family, env, init)
            track = [init, *(data.advance(family, env, a) for a in action)]
            if data.failed(family, np.asarray(track)).any():
                env.close()
                continue
            ports.append(env)
            history.append(track)
            controls.append(action)
            cues.append(cue)
            done += 1
    return ports, np.asarray(history), np.asarray(controls), cues, attempts


@torch.no_grad()
def control(net, params, eye, family, regimes, seed, strategy, device, cfg, *, random=False,
            mode="visual"):
    ports, history, past_actions, cues, attempted = dry_starts(family, regimes,
        cfg["mpc_trials_per_regime"], seed)
    device_rng = torch.Generator().manual_seed(seed + 21)
    raw_rng = np.random.default_rng(seed + 17)
    fail = np.zeros(len(ports), dtype=bool)
    failed_by_step = []
    if strategy == "oracle":
        hints = torch.as_tensor(cues, device=device, dtype=torch.float32)
    else:
        hints = None
    try:
        for _ in range(cfg["mpc_steps"]):
            if random:
                values = data.actions(family, raw_rng, (len(ports),))
            else:
                obs = data.encode(history, eye, family, device, mode)
                a = torch.as_tensor(past_actions[..., None], device=device, dtype=torch.float32)
                # Pass the hint explicitly only in the separately reported oracle control.
                if hints is None:
                    latent = data.context(obs, a, strategy)
                else:
                    latent = data.context(obs, a, "history")
                    latent[:, -1] = hints
                state = data.features(obs)[:, -1]
                chosen = balance.plan(net, params, state, latent, device_rng, cfg,
                                      lambda s: path_cost(family, s), discrete=family == "cartpole")
                values = chosen[:, 0].cpu().numpy()
            raw = history[:, -1].copy()
            for idx, (env, action) in enumerate(zip(ports, values)):
                if not fail[idx]:
                    raw[idx] = data.advance(family, env, float(action))
            fail |= data.failed(family, raw)
            history = np.concatenate((history[:, 1:], raw[:, None]), axis=1)
            past_actions = np.concatenate((past_actions[:, 1:], values[:, None]), axis=1)
            failed_by_step.append(float(fail.mean()))
    finally:
        for env in ports:
            env.close()
    by_cue = fail.reshape(len(regimes), -1).mean(axis=1).tolist()
    return {"failure": float(fail.mean()), "mean_failed": float(np.mean(failed_by_step)),
            "failure_by_regime": by_cue, "accepted": len(ports), "attempted": attempted,
            "failures_by_step": failed_by_step}


def regression_mse(net, params, batch):
    from torch.func import functional_call
    x, a, c, target = batch_data(batch, 0, len(batch[0]))
    with torch.no_grad():
        error = (functional_call(net, params, (x, a, c)) - target).square()
    return error.mean().item()


def train_old(net, params, stock, cfg, strategy, regimes=OLD):
    for raw, cue in zip(stock, regimes):
        old = data.materialize(raw, strategy, cue if strategy == "oracle" else None)
        for i in range(cfg["warm_steps"]):
            params = step(net, params, old, i * cfg["batch"], cfg["batch"], cfg["lr"])
    return params


def pilot(family, seed, device, eye):
    started = time.perf_counter()
    cfg = CFG
    stock = [data.collect(family, cfg["horizon"], cfg["warm_steps"] * cfg["batch"], 1,
                          p, 100003 * seed + 17 * i, eye, device) for i, p in enumerate(OLD)]
    held = [data.collect(family, cfg["horizon"], 384, 1, p, 111031 * seed + 59 * i,
                         eye, device) for i, p in enumerate(OLD + FUTURE)]
    stream = data.collect(family, cfg["horizon"], cfg["new_steps"] * cfg["batch"], 1,
                          FUTURE[0], 181031 * seed + 79, eye, device)
    results = {}
    for strategy in ("history", "snapshot", "no_actions", "oracle"):
        torch.manual_seed(seed * 131 + 1)
        model = VisualStep(cfg["width"]).to(device)
        params = train_old(model, dict(model.named_parameters()), stock, cfg, strategy)
        base = control(model, params, eye, family, OLD, seed * 813 + 31, strategy, device, cfg)
        eval_data = [data.materialize(raw, strategy, p if strategy == "oracle" else None)
                     for raw, p in zip(held, OLD + FUTURE)]
        old_mse = np.mean([regression_mse(model, params, d) for d in eval_data[:2]])
        new_before = regression_mse(model, params, eval_data[2])
        update = data.materialize(stream, strategy, FUTURE[0] if strategy == "oracle" else None)
        new = params
        for i in range(cfg["new_steps"]):
            new = step(model, new, update, i * cfg["batch"], cfg["batch"], cfg["lr"])
        test = control(model, new, eye, family, OLD, seed * 813 + 31, strategy, device, cfg)
        results[strategy] = {"old_mse": float(old_mse), "new_mse_before": new_before,
                             "new_mse_after": regression_mse(model, new, eval_data[2]),
                             "before": base, "after": test}
    results["random"] = control(None, None, eye, family, OLD, seed * 813 + 31, "history", device, cfg,
                                random=True)
    return {"methods": results, "seconds": time.perf_counter() - started,
            "peak_cuda_allocated": torch.cuda.max_memory_allocated() if device == "cuda" else None}


def save_sources(root, paths, plan):
    files = {name: Path(__file__).with_name(name).read_bytes() for name in paths}
    for name, content in files.items():
        (root / name).write_bytes(content)
    (root / "plan.md").write_bytes(Path(plan).read_bytes())
    return {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}


def metadata(hashes, device):
    return {"status": "running", "command": sys.argv, "sources": hashes,
            "started": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--eye-steps", type=int, default=180)
    parser.add_argument("--id", default="V00-visual-pilot")
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = Path("runs") / args.id
    output.mkdir(parents=True, exist_ok=False)
    hashes = save_sources(output, ("visual_data.py", "visual_pilot.py", "balance.py", "cartpole.py",
                                    "run.py", "propagation.py", "adaptation.py", "protection.py"),
                          "configs/visual_pilot.md")
    start = time.perf_counter()
    eye, metrics = data.train_eye(args.device, 67003, args.eye_steps)
    metrics["seconds"] = time.perf_counter() - start
    metrics["peak_cuda_allocated"] = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
    write_json(output / "eye_metrics.json", metrics)
    torch.save(eye.state_dict(), output / "eye.pt")
    print("eye", metrics, flush=True)
    if metrics["angle_mae_rad"] > 0.025:
        raise SystemExit("Visual encoder did not satisfy the predeclared calibration gate")
    for family, seed in itertools.product(FAMILIES, (701, 709)):
        folder = output / f"{family}-{seed}"
        folder.mkdir()
        write_json(folder / "config.json", {**CFG, "family": family, "seed": seed, "device": args.device,
                                             "old": OLD, "future": FUTURE, "eye_steps": args.eye_steps})
        meta = metadata(hashes, args.device)
        write_json(folder / "metadata.json", meta)
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            record = pilot(family, seed, args.device, eye)
            write_json(folder / "metrics.json", record)
            meta["status"] = "ok"
            print(folder.name, {k: ([v["before"]["failure"], v["after"]["failure"]] if
                  "before" in v else v["failure"]) for k, v in record["methods"].items()},
                  "wall", round(record["seconds"], 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(folder / "metadata.json", meta)


if __name__ == "__main__":
    main()
