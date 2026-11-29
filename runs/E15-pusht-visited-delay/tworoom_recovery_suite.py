"""Generate matched TwoRoom layouts and certify recoverability under physical variation."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_certificate import PlantBound, position
from tworoom_recovery import SEEDS, held_cases, path_to_goal


PROFILES = ((0,1.), (15,1.), (35,1.), (60,1.), (90,1.),
            (0,.70), (0,.85), (0,1.15), (0,1.25),
            (25,.80), (50,1.15), (80,.75))
BUDGETS = (15,25,40)


def transform(degrees):
    c,s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.asarray([[c,s],[-s,c]],dtype=np.float32)


def set_speed(env, multiplier):
    speed = env.variation_space["agent"]["speed"]
    scaled = float(speed.value.item()) * multiplier
    speed.set_value(np.array([np.clip(scaled,1.75,10.5)],dtype=np.float32))


def label(remaining, need, witnessed_steps):
    if witnessed_steps is not None and witnessed_steps <= remaining:
        if need > remaining + 1e-4:
            raise RuntimeError("Successful continuation contradicts the reachability certificate")
        return "witnessed"
    return "impossible" if need > remaining + 1e-4 else "unknown"


def run(scene, seed, budgets, directed):
    rng = np.random.default_rng(seed+311)
    random_prefixes = rng.uniform(-1,1,(len(scene["episode"]),5,2))
    env = sv.make_env("tworoom")
    output = {}
    try:
        for degree, multiplier in PROFILES:
            gain = transform(degree)
            name = f"rotation-{degree}_speed-{multiplier:g}"
            profile = []
            for i, stamp in enumerate(scene["episode"]):
                bridge.initialize(env, scene, i, "tworoom", physics=lambda e: set_speed(e,multiplier))
                start = position(env)
                goal = scene["goal"][i]
                bound = PlantBound.from_env(env)
                distance = bound.directed_distance if directed else bound.distance
                initial_need = distance(start,goal)
                initial_folded = bound.distance(start,goal)
                initial_path = path_to_goal(env, gain)
                initial_witness = None if initial_path is None else len(initial_path)
                prefixes = {}
                away = start-goal
                away = gain.T @ (away / max(1.,float(np.max(abs(away)))))
                for key, commands in (("away",np.repeat(away[None],5,axis=0)),
                                      ("random",random_prefixes[i])):
                    bridge.initialize(env,scene,i,"tworoom",physics=lambda e: set_speed(e,multiplier))
                    bound = PlantBound.from_env(env)
                    distance = bound.directed_distance if directed else bound.distance
                    needs, folded, arrived_at = [], [], None
                    for t, action in enumerate(commands,1):
                        initial_pose = position(env)
                        before = bound.projected(initial_pose)
                        arrived = bridge.step(env,[action],gain)
                        next_pose = position(env)
                        after = bound.projected(next_pose)
                        if np.max(abs(after-before)) > bound.speed + 5e-5:
                            raise RuntimeError("The trajectory exceeded the folded speed assumption")
                        if directed:
                            for sign in (-1,1):
                                u = bound.forward_coordinate(initial_pose[bound.normal],sign)
                                v = bound.forward_coordinate(next_pose[bound.normal],sign)
                                if v-u > bound.speed+5e-5:
                                    raise RuntimeError("The trajectory exceeded the directed speed assumption")
                        needs.append(distance(next_pose,goal))
                        folded.append(bound.distance(next_pose,goal))
                        if arrived:
                            arrived_at = t
                            break
                    later = None if arrived_at else path_to_goal(env,gain)
                    witness = arrived_at if arrived_at else (None if later is None else 5 + len(later))
                    prefixes[key] = {"lower_steps_after_each_action":needs,
                                     "folded_steps_after_each_action":folded,
                                     "witness_steps_from_start":witness,
                                     "labels":{str(b):label(b-len(needs),needs[-1],
                                                             None if witness is None else witness-len(needs))
                                               for b in budgets},
                                     "folded_labels":{str(b):label(b-len(folded),folded[-1],
                                                                    None if witness is None else witness-len(folded))
                                                        for b in budgets},
                                     "first_certificate":{str(b):next((t for t,x in enumerate(needs,1)
                                                                       if x > b-t+1e-4),None)
                                                          for b in budgets}}
                profile.append({"episode":int(stamp),"initial_lower_steps":initial_need,
                                "initial_witness_steps":initial_witness,
                                "initial_labels":{str(b):label(b,initial_need,initial_witness) for b in budgets},
                                "initial_folded_labels":{str(b):label(b,initial_folded,initial_witness) for b in budgets},
                                "speed":bound.speed,"branches":prefixes})
            output[name] = profile
        return {"profiles":output,"budgets":budgets,
                "scenes":[{"episode":int(x),"start":s.tolist(),"goal":g.tolist()}
                          for x,s,g in zip(scene["episode"],scene["start"],scene["goal"])]}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S20-tworoom-suite")
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS[:2])
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--directed",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    filenames = ("tworoom_recovery_suite.py","tworoom_certificate.py","tworoom_recovery.py","visual_two_probe.py",
                 "visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py","pusht_continual.py",
                 "pusht_data_bridge.py","pusht_witness.py","standard_visual.py","protection.py","propagation.py","run.py")
    sources = {}
    for name in filenames:
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    plan = "tworoom_directed_bound" if args.directed else "tworoom_recovery_suite"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    budgets = (10,15,20,25,40) if args.directed else BUDGETS
    for seed in args.seeds:
        folder = root/str(seed)
        folder.mkdir()
        write_json(folder/"config.json",{"seed":seed,"trials":args.trials,"profiles":PROFILES,"budgets":budgets,
                                         "directed":args.directed})
        metadata = {"status":"running","sources":sources,"command":sys.argv,"torch":torch.__version__,
                    "started":datetime.now(timezone.utc).isoformat(),"hardware":"CPU"}
        write_json(folder/"metadata.json",metadata)
        started = time.perf_counter()
        try:
            start = 110000+5000*SEEDS.index(seed)
            scene,_ = held_cases(seed,args.trials,(38.,77.),True,generation_start=start,gains=(None,))
            result = run(scene,seed,budgets,args.directed)
            elapsed = time.perf_counter()-started
            write_json(folder/"metrics.json",{**result,"seconds":elapsed})
            metadata["status"] = "ok"
            print(seed,len(result["profiles"]),len(result["scenes"]),round(elapsed,1),flush=True)
        except Exception as error:
            metadata.update(status="error",error=repr(error))
            raise
        finally:
            metadata["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(folder/"metadata.json",metadata)


if __name__ == "__main__":
    main()
