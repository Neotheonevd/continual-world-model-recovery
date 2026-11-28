"""Frozen official LeWorldModel in the author's visual control environments."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution
from importlib.util import module_from_spec, spec_from_loader
import json
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from run import write_json


HORIZON = 5
BLOCK = 5
BUDGET = 50
ENV_IDS = {"pusht": "swm/PushT-v1", "reacher": "swm/ReacherDMControl-v0"}


def load_model(bundle, task, device):
    from transformers import ViTConfig, ViTModel

    sys.path.insert(0, str(bundle / "official"))
    from jepa import JEPA
    from module import ARPredictor, Embedder, MLP

    folder = bundle / task
    spec = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    arch = spec["encoder"]
    if arch["size"] != "tiny":
        raise ValueError("The official weights must use the ViT-Tiny encoder")
    encoder = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                                intermediate_size=768, image_size=arch["image_size"],
                                patch_size=arch["patch_size"]), add_pooling_layer=False,
                       use_mask_token=arch["use_mask_token"])

    def settings(name):
        return {k: v for k, v in spec[name].items() if k != "_target_"}

    def mlp(name):
        return MLP(**{k: v for k, v in settings(name).items() if k != "norm_fn"}, norm_fn=nn.BatchNorm1d)

    model = JEPA(encoder, ARPredictor(**settings("predictor")), Embedder(**settings("action_encoder")),
                 mlp("projector"), mlp("pred_proj"))
    state_dict = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode(model, images, device):
    x = torch.as_tensor(np.stack(images), device=device).permute(0, 3, 1, 2).float() / 255
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225])[None, :, None, None]
    if x.shape[-2:] != (224, 224):
        x = torch.nn.functional.interpolate(x, (224, 224), mode="bilinear", antialias=True)
    return model.encode({"pixels": x[:, None]})["emb"][:, 0]


def decode_actions(sequence, mean, scale):
    return (sequence * scale + mean).clamp(-1, 1)


def rollout(model, state, controls):
    count, samples, horizon, width = controls.shape
    embeddings = state[:, None, None].expand(-1, samples, 1, -1).reshape(count * samples, 1, -1)
    moves = model.action_encoder(controls.reshape(-1, horizon, width))
    rollout_steps = []
    for t in range(horizon):
        predicted = model.predict(embeddings, moves[:, max(0, t - 2):t + 1])[:, -1:]
        rollout_steps.append(predicted.reshape(count, samples, 1, -1))
        embeddings = torch.cat((embeddings, predicted), dim=1)[:, -3:]
    return torch.cat(rollout_steps, dim=2)


@torch.no_grad()
def plan(model, state, goal, stats, n, rounds, rng, initial=None):
    mean, scale = stats
    n_worlds = state.shape[0]
    loc = state.new_zeros((n_worlds, HORIZON, BLOCK, mean.numel())) if initial is None else initial
    spread = torch.ones_like(loc)
    elite_count = max(4, n // 10)
    lo = (-1 - mean) / scale
    hi = (1 - mean) / scale
    for _ in range(rounds):
        noise = torch.randn((n_worlds, n, HORIZON, BLOCK, mean.numel()), generator=rng, device=state.device)
        bank = (loc[:, None] + noise * spread[:, None]).clamp(lo, hi)
        bank[:, 0] = loc.clamp(lo, hi)
        forecast = rollout(model, state, bank.flatten(-2))
        loss = (forecast[:, :, -1] - goal[:, None]).square().sum(-1)
        elite = loss.topk(elite_count, largest=False).indices
        selected = bank[torch.arange(n_worlds, device=state.device)[:, None], elite]
        loc = selected.mean(1)
        spread = selected.std(1).clamp_min(0.08)
    return selected[:, 0], bank, elite[:, 0]


@dataclass
class Scenario:
    seed: int
    goal: np.ndarray
    frame: np.ndarray
    witness: np.ndarray
    start: np.ndarray


def make_env(task):
    # Use the published environment code without loading its dataset backends.
    if "stable_worldmodel" not in sys.modules:
        root = distribution("stable-worldmodel").locate_file("stable_worldmodel")
        namespace = module_from_spec(spec_from_loader("stable_worldmodel", loader=None, is_package=True))
        namespace.__path__ = [str(root)]
        sys.modules["stable_worldmodel"] = namespace
    import stable_worldmodel.utils  # Used by the released variation spaces.
    import stable_worldmodel.envs  # Registers the authors' evaluation worlds.

    kwargs = {"task": "qpos_match"} if task == "reacher" else {}
    extra_ids = {"tworoom": "swm/TwoRoom-v1", "cube": "swm/OGBCube-v0"}
    if task == "cube":
        kwargs.update(env_type="single", ob_type="states", multiview=False, width=224, height=224,
                      visualize_info=False, terminate_at_goal=False, mode="data_collection")
    env_id = extra_ids[task] if task in extra_ids else ENV_IDS[task]
    return gym.make(env_id, disable_env_checker=True, **kwargs).unwrapped


def observation(env, task):
    return env._get_obs() if task == "pusht" else env.env.physics.data.qpos.copy()


def distance(task, a, b):
    if task == "pusht":
        return np.linalg.norm(a[:4] - b[:4])
    delta = (a - b + np.pi) % (2 * np.pi) - np.pi
    return np.linalg.norm(delta)


def assigned_goal(env, task, goal):
    if task == "pusht":
        env._set_goal_state(goal.copy())
    else:
        env.set_target_qpos(goal.copy())


def shown_frame(env):
    return np.asarray(env.render(), dtype=np.uint8).copy()


def sample_action(task, env, rng):
    if task == "reacher":
        return rng.uniform(-1, 1, 2).astype(np.float32)
    state = env._get_obs()
    toward_block = (state[2:4] - state[:2]) / 100
    return (toward_block + rng.uniform(-1.0, 1.0, 2)).clip(-1, 1).astype(np.float32)


def witnessed(env, task, seed):
    env.reset(seed=seed)
    if task == "reacher":
        env.env.task.target_qpos = None
    start = observation(env, task)
    rng = np.random.default_rng(seed + 91003)
    acts = []
    for _ in range(BLOCK * HORIZON):
        a = sample_action(task, env, rng)
        env.step(a)
        acts.append(a)
    target = observation(env, task)
    separated = (distance(task, start, target) > (50 if task == "pusht" else .35))
    if task == "pusht":
        separated &= np.linalg.norm(start[2:4] - target[2:4]) > 22
    if not separated:
        return None
    assigned_goal(env, task, target)
    return Scenario(seed, target, shown_frame(env), np.stack(acts), start)


def begin(env, task, scenario):
    env.reset(seed=scenario.seed)
    if not np.allclose(observation(env, task), scenario.start, atol=1e-7):
        raise RuntimeError("The same physical seed did not restore the episode start")
    assigned_goal(env, task, scenario.goal)


def verify_witness(env, task, scenario):
    begin(env, task, scenario)
    for a in scenario.witness:
        _, _, terminated, _, _ = env.step(a)
        if terminated:
            return True
    return False


def make_scenarios(task, seed, count):
    env = make_env(task)
    result = []
    try:
        for i in range(count * 18):
            item = witnessed(env, task, seed * 10009 + 31 * i)
            if item and verify_witness(env, task, item):
                result.append(item)
            if len(result) == count:
                break
    finally:
        env.close()
    if len(result) < count:
        raise RuntimeError(f"Collected {len(result)} of {count} physically witnessed goals for {task}")
    return result


def calibration(task, size=720):
    env = make_env(task)
    rng = np.random.default_rng(552739)
    actions = []
    try:
        for i in range(size // 30):
            env.reset(seed=723033 + i)
            for _ in range(30):
                a = sample_action(task, env, rng)
                env.step(a)
                actions.append(a)
    finally:
        env.close()
    array = np.stack(actions)
    return array.mean(0), array.std(0).clip(.1)


def evaluate(task, model, scenarios, devices, stats, n, rounds, seed, *, random=False):
    rng = np.random.default_rng(seed + 321)
    torch_rng = torch.Generator(device=devices).manual_seed(seed + 107)
    envs = [make_env(task) for _ in scenarios]
    success = np.zeros(len(scenarios), dtype=bool)
    closest = np.full(len(scenarios), np.inf)
    warm = None
    try:
        for env, scene in zip(envs, scenarios):
            begin(env, task, scene)
        goal = None if random else encode(model, [s.frame for s in scenarios], devices)
        for _ in range(BUDGET // BLOCK):
            if success.all():
                break
            if random:
                actions = rng.uniform(-1, 1, (len(scenarios), BLOCK, 2)).astype(np.float32)
            else:
                state = encode(model, [shown_frame(env) for env in envs], devices)
                chosen, _, _ = plan(model, state, goal, stats, n, rounds, torch_rng, warm)
                actions = decode_actions(chosen[:, 0], *stats).cpu().numpy()
                warm = torch.cat((chosen[:, 1:], torch.zeros_like(chosen[:, :1])), dim=1)
            for i, (env, values, scene) in enumerate(zip(envs, actions, scenarios)):
                if success[i]:
                    continue
                for command in values:
                    _, _, done, _, _ = env.step(command)
                    closest[i] = min(closest[i], distance(task, observation(env, task), scene.goal))
                    if done:
                        success[i] = True
                        break
    finally:
        for env in envs:
            env.close()
    return {"success": float(success.mean()), "outcomes": success.astype(int).tolist(), "closest": closest.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=ENV_IDS, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=(1423, 1427))
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=False)
    files = {"standard_visual.py": Path(__file__).read_bytes(),
             "run.py": Path(__file__).with_name("run.py").read_bytes()}
    for name, data in files.items():
        (out / name).write_bytes(data)
    (out / "plan.md").write_bytes(Path("configs/visual_benchmark_bridge.md").read_bytes())
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    weights = hashlib.sha256((args.bundle / args.task / "weights.pt").read_bytes()).hexdigest()
    model = load_model(args.bundle, args.task, args.device)
    statistics = calibration(args.task)
    stats = tuple(torch.as_tensor(x, device=args.device) for x in statistics)
    for seed in args.seeds:
        part = out / str(seed)
        part.mkdir()
        write_json(part / "config.json", {"seed": seed, "task": args.task, "mpc_samples": args.samples,
                                         "mpc_rounds": args.rounds, "trials": args.trials, "block": BLOCK,
                                         "horizon": HORIZON, "budget": BUDGET, "weights_sha256": weights})
        meta = {"sources": hashes, "status": "running", "started": datetime.now(timezone.utc).isoformat(),
                "torch": torch.__version__, "command": sys.argv,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU"}
        write_json(part / "metadata.json", meta)
        started = time.perf_counter()
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            scenes = make_scenarios(args.task, seed, args.trials)
            results = {mode: evaluate(args.task, model, scenes, args.device, stats, args.samples, args.rounds,
                                      seed * 991 + 11, random=mode == "random") for mode in ("pretrained", "random")}
            record = {"methods": results, "verified_witnesses": len(scenes), "checkpoint": weights,
                      "scenario_seeds": [s.seed for s in scenes], "action_stats": [x.tolist() for x in statistics],
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                      "seconds": time.perf_counter() - started}
            write_json(part / "metrics.json", record)
            meta["status"] = "ok"
            print(seed, {k: v["success"] for k, v in results.items()}, round(record["seconds"], 2), flush=True)
        except Exception as exc:
            meta.update(status="error", error=repr(exc))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part / "metadata.json", meta)


if __name__ == "__main__":
    main()
