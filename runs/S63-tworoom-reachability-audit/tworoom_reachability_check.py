"""Check S62's continuous action label solver against native TwoRoom controls."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import inspect
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_certificate import PlantBound, position
from tworoom_reachability import RoomReachability
from tworoom_recovery_delay import SOURCES


def check_seed(seed, args):
    rng = np.random.default_rng(seed)
    env = sv.make_env("tworoom")
    counters = Counter()
    try:
        for axis in (0,1):
            env.reset(seed=seed+axis)
            env.variation_space["wall"]["axis"].set_value(axis)
            env._cache_params()
            goal = env.target_position.numpy().copy()
            solver = RoomReachability(env,goal,args.deadline)
            bound = PlantBound.from_env(env)
            counters["outer_merges"] += solver.outer_truncations
            counters["inner_trim"] += solver.inner_truncations
            for i in range(args.transitions):
                q = rng.uniform(solver.arena_low,solver.arena_high,2).astype(np.float32)
                if i%2:
                    q[bound.normal] = rng.uniform(*bound_to_center(bound))
                left = int(rng.integers(1,args.deadline+1))
                cmd = rng.uniform(-1,1,2).astype(np.float32)
                env._set_state(q.copy())
                unreachable = solver.impossible(q,left)
                loose = bound.directed_distance(q,goal)>left+1e-4
                now = bridge.step(env,[cmd])
                after = position(env)
                if unreachable and (now or not solver.impossible(after,left-1)):
                    raise RuntimeError(f"Backward outer set violated on axis {axis}, horizon {left}")
                counters["steps"] += 1
                counters["outer_impossible"] += int(unreachable)
                counters["folded_impossible"] += int(loose)
                counters["outer_only_impossible"] += int(unreachable and not loose)
                if i%4==0:
                    env._set_state(q.copy())
                    path,used = solver.witness(env,left)
                    counters["route_checks"] += 1
                    counters["route_search_steps"] += used
                    if path is not None:
                        counters["inner_witnesses"] += 1
                        if unreachable or len(path)>left or (path and not bridge.step(env,path)):
                            raise RuntimeError("Constructed route contradicted native replay")
        return {**counters,"native_source_sha256":hashlib.sha256(Path(inspect.getfile(type(env))).read_bytes()).hexdigest()}
    finally:
        env.close()


def bound_to_center(bound):
    return bound.center-bound.half_width-7,bound.center+bound.half_width+7


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--name",required=True)
    cli.add_argument("--seeds",type=int,nargs="+",default=(4087,4091))
    cli.add_argument("--transitions",type=int,default=640)
    cli.add_argument("--deadline",type=int,default=25)
    args = cli.parse_args()
    torch.set_num_threads(2)
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    archive = {}
    for name in ("tworoom_reachability_check.py","tworoom_reachability.py",*SOURCES):
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        archive[name] = hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/tworoom_reachability_audit.md").read_bytes())
    for seed in args.seeds:
        part = root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**vars(args),"seed":seed})
        meta = {"status":"running","sources":archive,"command":sys.argv,"hardware":"CPU",
                "started":datetime.now(timezone.utc).isoformat()}
        write_json(part/"metadata.json",meta)
        start = time.perf_counter()
        try:
            output = check_seed(seed,args)
            write_json(part/"metrics.json",{**output,"seconds":time.perf_counter()-start})
            meta["status"] = "ok"
            print(seed,output,flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__ == "__main__":
    main()
