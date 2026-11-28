"""Qualify official five-action Visual OGBench Cube before testing drift."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle
import torch

from run import write_json
import standard_visual as sv


def physical_position(env):
    return env._data.joint("object_joint_0").qpos[:3].copy()


def sampled_path(env, seed):
    np.random.seed(seed)
    observation, information = env.reset(seed=seed)
    oracle = CubePlanOracle(env=env, noise=0.0)
    oracle.reset(observation, information)
    actions, trajectory = [], [physical_position(env)]
    for _ in range(100):
        action = oracle.select_action(observation, information)
        actions.append(action)
        observation, _, _, _, information = env.step(action)
        trajectory.append(physical_position(env))
        if oracle.done:
            break
    return np.asarray(actions), trajectory


def initialize(env, seed, initial_commands):
    np.random.seed(seed)
    env.reset(seed=seed)
    for action in initial_commands:
        env.step(action)


def tasks(env, seed, count):
    rows = []
    for identifier in range(seed*1000, seed*1000+240):
        actions, positions = sampled_path(env, identifier)
        possible = range(0, len(actions)-24, 5)
        start = next((k for k in possible if np.linalg.norm(positions[k]-positions[k+25]) >= .055), None)
        if start is None:
            continue
        initialize(env, identifier, actions[:start])
        if not np.allclose(physical_position(env), positions[start], atol=1e-6):
            continue
        for action in actions[start:start+25]:
            env.step(action)
        if not np.allclose(physical_position(env), positions[start+25], atol=1e-5):
            continue
        rows.append((identifier, actions[:start], positions[start+25], sv.shown_frame(env), start))
        if len(rows) == count:
            return rows
    raise RuntimeError("The scripted Cube policy did not give enough witnessed distinct goals")


def hit(env, action, target):
    env.step(action)
    return bool(np.linalg.norm(physical_position(env) - target) <= .04)


def score(base, env, scene, scale, args, seed):
    identifier, prefix, target, image, _ = scene
    actions = np.random.default_rng(seed).uniform(-1.,1.,(50,5))
    initialize(env, identifier, prefix)
    random_done = any(hit(env,action,target) for action in actions)
    initialize(env, identifier, prefix)
    goal = sv.encode(base, [image], args.device)
    rng = torch.Generator(device=args.device).manual_seed(seed)
    achieved = False
    for _ in range(2):
        current = sv.encode(base, [sv.shown_frame(env)], args.device)
        prediction, _, _ = sv.plan(base,current,goal,scale,args.samples,args.rounds,rng)
        proposed = sv.decode_actions(prediction[0], *scale).flatten(0,1).cpu().numpy()
        achieved = any(hit(env,action,target) for action in proposed)
        if achieved:
            break
    return int(achieved), int(random_done)


def trial(model, args, seed):
    env = sv.make_env("cube")
    try:
        samples = np.concatenate([sampled_path(env, 10_000_000+50*seed+i)[0] for i in range(10)])
        normal = tuple(torch.as_tensor(x,dtype=torch.float32,device=args.device)
                       for x in (samples.mean(axis=0), np.maximum(.05,samples.std(axis=0))))
        scenes = tasks(env, seed, args.trials)
        results = [score(model,env,scene,normal,args,seed*9301+i) for i,scene in enumerate(scenes)]
        frozen, random = zip(*results)
        return {"frozen":frozen,"random":random,"episodes":[scene[0] for scene in scenes],
                "windows":[scene[-1] for scene in scenes],"witness_count":len(scenes),
                "normalization":[value.cpu().tolist() for value in normal]}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S16-cube-qualification")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    parser.add_argument("--seeds",nargs="+",type=int,default=(2411,2417))
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--samples",type=int,default=300)
    parser.add_argument("--rounds",type=int,default=30)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    root = Path("runs") / args.name
    root.mkdir(parents=True,exist_ok=False)
    hashes = {}
    for name in ("cube_gate.py","standard_visual.py","run.py"):
        content = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/visual_cube_gate.md").read_bytes())
    model = sv.load_model(args.bundle,"cube",args.device)
    for seed in args.seeds:
        folder = root/str(seed)
        folder.mkdir()
        options = {k:v for k,v in vars(args).items() if k!="bundle"}
        write_json(folder/"config.json",{**options,"seed":seed})
        meta = {"status":"running","sources":hashes,"command":sys.argv,"torch":torch.__version__,
                "started":datetime.now(timezone.utc).isoformat(),
                "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(folder/"metadata.json",meta)
        start = time.perf_counter()
        try:
            if args.device=="cuda":
                torch.cuda.reset_peak_memory_stats()
            result = trial(model,args,seed)
            elapsed = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated() if args.device=="cuda" else None
            write_json(folder/"metrics.json",{**result,"seconds":elapsed,"peak_cuda_bytes":peak})
            meta["status"]="ok"
            print(seed,sum(result["frozen"]),sum(result["random"]),result["witness_count"],round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(folder/"metadata.json",meta)


if __name__=="__main__":
    main()
