"""Verify a conservative continuous reachability lower bound in TwoRoom."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_recovery import ROTATION, SEEDS, held_cases, training_set
from visual_actuator_context import ActionAdapter, evidence, fit, prepare_starts
from visual_two_probe import plan


@dataclass
class PlantBound:
    normal: int
    center: float
    half_width: float
    speed: float
    doors: list
    radius: float = 16.

    @classmethod
    def from_env(cls, env):
        radius = float(env.variation_space["agent"]["radius"].value.item())
        speed = float(env.variation_space["agent"]["speed"].value.item())
        half_width = env.wall_thickness // 2 + radius + .5
        doors = [(float(c-h-1.75),float(c+h+1.75)) for c,h in zip(env.door_positions,env.door_sizes)]
        return cls(0 if env.wall_axis == 1 else 1, float(env.wall_pos), half_width, speed, doors)

    def fold(self, normal):
        return normal - np.clip(normal - (self.center-self.half_width), 0., 2*self.half_width)

    def projected(self, q):
        return np.array([self.fold(q[self.normal]), q[1-self.normal]])

    def forward_coordinate(self, normal, direction):
        coordinate = direction * (normal-self.center)
        return coordinate - np.clip(coordinate,0.,self.half_width)

    def via_door(self, source_depth, goal_depth, source_tangent, goal_tangent):
        breaks = np.array([source_tangent-source_depth,source_tangent+source_depth,
                           goal_tangent-goal_depth,goal_tangent+goal_depth])
        choices = np.concatenate([np.concatenate(([lo,hi],np.clip(breaks,lo,hi))) for lo,hi in self.doors])
        return float((np.maximum(source_depth,abs(source_tangent-choices)) +
                      np.maximum(goal_depth,abs(goal_tangent-choices))).min())

    def needs_door(self, position, goal):
        source = position[self.normal]-self.center
        target = goal[self.normal]-self.center
        return source*target<0 and abs(target)>self.radius and self.speed<=self.half_width and bool(self.doors)

    def distance(self, position, goal):
        src, dst = self.projected(position), self.projected(goal)
        free = max(abs(src-dst))
        if self.needs_door(position,goal):
            wall = self.center - self.half_width
            free = max(free,self.via_door(abs(src[0]-wall),abs(dst[0]-wall),src[1],dst[1]))
        return max(0., float(free-self.radius)/self.speed)

    def directed_distance(self, position, goal):
        folded = self.distance(position,goal)
        if not self.needs_door(position,goal):
            return folded
        direction = np.sign(goal[self.normal]-self.center)
        before = -self.forward_coordinate(position[self.normal],direction)
        after = self.forward_coordinate(goal[self.normal],direction)
        path = self.via_door(before,after,position[1-self.normal],goal[1-self.normal])
        return max(folded,float(path-self.radius)/self.speed)


def position(env):
    return env.agent_position.numpy().copy()


@torch.no_grad()
def evaluate(base, models, scenes, args, seed, mode_at_step, shared=None, *, gain=ROTATION, route=None, physics=None,
             directed=False, landmark=None, controller=None):
    envs = [sv.make_env("tworoom") for _ in scenes["episode"]]
    outcomes = [None]*len(envs)
    impossible = [None] * len(envs)
    exits = [[] for _ in envs]
    projection_errors = 0
    try:
        for i,env in enumerate(envs):
            bridge.initialize(env, scenes, i, "tworoom", physics=physics)
        bounds = [PlantBound.from_env(env) for env in envs]

        def step_many(actions, t):
            nonlocal projection_errors
            for i,(env,bound) in enumerate(zip(envs,bounds)):
                if outcomes[i] is not None:
                    continue
                for k,a in enumerate(actions[i], 1):
                    before = position(env)
                    stamp = t+k
                    applied_gain = gain(stamp-1) if callable(gain) else gain
                    finished = bridge.step(env,[a],applied_gain)
                    state = position(env)
                    if np.max(abs(bound.projected(state)-bound.projected(before))) > bound.speed+5e-5:
                        projection_errors += 1
                    if directed:
                        for direction in (-1,1):
                            move = (bound.forward_coordinate(state[bound.normal],direction) -
                                    bound.forward_coordinate(before[bound.normal],direction))
                            if move>bound.speed+5e-5:
                                projection_errors += 1
                    lower_bound = bound.directed_distance if directed else bound.distance
                    need = lower_bound(state,scenes["goal"][i])
                    exits[i].append([stamp, float(need), *state.tolist()])
                    if need > args.budget-stamp+1e-4 and impossible[i] is None:
                        impossible[i] = stamp
                    if finished:
                        outcomes[i] = stamp
                        if impossible[i] is not None:
                            raise RuntimeError("A verified success contradicted the impossibility certificate")
                        break

        if shared is None:
            goal = sv.encode(base,scenes["frames"],args.device)
            start = 0
        else:
            # Re-execute the shared prefix so every physical step has a recorded bound.
            prefix, completed, _, _, goal, _, _ = shared
            step_many(prefix,0)
            if [x is not None for x in outcomes] != list(completed):
                raise RuntimeError("Physical probe was not reproduced")
            start = sv.BLOCK
        auxiliary = {}
        previous = None
        for t in range(start,args.budget,sv.BLOCK):
            current = sv.encode(base,[sv.shown_frame(env) for env in envs],args.device)
            horizon = min(5,(args.budget-t)//5)
            selection = route if route is not None else np.full(len(envs),int(t>=mode_at_step))
            if controller is None:
                actions = plan(models,current,goal,selection,args,seed,t,horizon)[:,0]
            else:
                eligible = [outcome is None and stamp is None for outcome,stamp in zip(outcomes,impossible,strict=True)]
                actions = controller(models[0],current,goal,envs,bounds,eligible,t,horizon)
            if landmark==t and previous is not None:
                active = [i for i in range(len(envs)) if outcomes[i] is None and impossible[i] is None]
                rng = torch.Generator(device=args.device).manual_seed(seed*313+t)
                likelihoods = []
                for indices in np.array_split(np.arange(len(envs)),(len(envs)+args.parallel-1)//args.parallel):
                    candidates = bridge.cem(models[0],current[indices],goal[indices],args.samples,args.rounds,rng,
                                            horizon=horizon,return_elites=True)[:,:,0].flatten(-2)
                    anchor = candidates[:,0]
                    spread = candidates[:,1:].std(1).clamp_min(.08)
                    actual = ((actions[indices]-models[0].mean)/models[0].scale).flatten(-2)
                    nll = (.5*((actual-anchor)/spread).square()+spread.log()).mean(-1)
                    likelihoods.extend(nll.cpu().tolist())
                before, issued = previous
                errors = evidence(models,before,current,issued)[:,0].cpu().tolist()
                features = {}
                for i in active:
                    where = position(envs[i])
                    target = scenes["goal"][i]
                    slack = args.budget-t-bounds[i].directed_distance(where,target)
                    features[i] = [float(np.linalg.norm(where-target)),errors[i],likelihoods[i],slack]
                auxiliary["landmark"] = features
            if landmark is not None:
                previous = current, ((actions-models[0].mean)/models[0].scale).flatten(1)
            if t == 15:
                before, issued = current, ((actions-models[0].mean)/models[0].scale).flatten(1)
            step_many(actions.cpu().numpy(), t)
            if t == 15:
                after = sv.encode(base, [sv.shown_frame(env) for env in envs], args.device)
                auxiliary["prediction_mse"] = evidence(models, before, after, issued)[:,0].cpu().tolist()
        return {"success":[int(t is not None) for t in outcomes],"success_steps":outcomes,
                "first_impossible":impossible,"traces":exits,"projection_errors":projection_errors,**auxiliary}
    finally:
        for env in envs:
            env.close()


def trial(base, args, seed):
    records = training_set(seed)
    generation_start = None if args.landmark is None else 275000+5000*SEEDS.index(seed)
    scenes, witness = held_cases(seed,args.trials,(38.,77.),True,generation_start=generation_start)
    commands = torch.as_tensor(records["train_commands"], device=args.device)
    stats = commands.mean((0,1)), commands.std((0,1))
    fresh = pc.record(base,stats,records,"train",ROTATION,args.device,"tworoom")
    original = ActionAdapter(base,torch.eye(2,device=args.device),stats)
    fitted = fit(base,fresh,stats,seed+3189,args.steps)
    models = [original,fitted]
    seed_id = seed+19
    shared = prepare_starts(base,models,scenes,args,seed_id,ROTATION,"planned",0)
    methods = {name:evaluate(base,models,scenes,args,seed_id,step,shared,
                             directed=args.landmark is not None,landmark=args.landmark)
               for name,step in (("early",5),("mid",15),("late",25),("fixed",args.budget))}
    if any(item["projection_errors"] for item in methods.values()):
        raise RuntimeError("The tested path violates the folded-speed premise")
    return {"methods":methods,"witness_lengths":witness,"episode":scenes["episode"].tolist(),
            "matrix":fitted.matrix.cpu().tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--name",default="S18-tworoom-certificate")
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--samples",type=int,default=160)
    parser.add_argument("--rounds",type=int,default=16)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--steps",type=int,default=180)
    parser.add_argument("--budget",type=int,choices=(30,50),default=30)
    parser.add_argument("--landmark",type=int,choices=(10,15,20))
    args = parser.parse_args()
    args.task = "tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = sv.load_model(args.bundle,args.task,args.device)
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    source_files = ("tworoom_certificate.py","tworoom_recovery.py","visual_two_probe.py","visual_actuator_context.py",
                    "visual_recovery_pipeline.py","unseen_actuator.py","pusht_continual.py","pusht_data_bridge.py",
                    "pusht_witness.py","standard_visual.py","protection.py","propagation.py","run.py")
    sources = {}
    for name in source_files:
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    plan = "tworoom_diagnostic_prediction" if args.landmark is not None else "tworoom_certificate"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        folder = root/str(seed)
        folder.mkdir()
        write_json(folder/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed})
        metadata={"status":"running","sources":sources,"command":sys.argv,"torch":torch.__version__,
                  "started":datetime.now(timezone.utc).isoformat(),
                  "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(folder/"metadata.json",metadata)
        started=time.perf_counter()
        try:
            if args.device=="cuda":
                torch.cuda.reset_peak_memory_stats()
            result=trial(model,args,seed)
            elapsed=time.perf_counter()-started
            peak=torch.cuda.max_memory_allocated() if args.device=="cuda" else None
            write_json(folder/"metrics.json",{**result,"seconds":elapsed,"peak_cuda_bytes":peak})
            metadata["status"]="ok"
            summary={k:[sum(v["success"]),sum(t is not None and t<args.budget for t in v["first_impossible"])]
                     for k,v in result["methods"].items()}
            print(seed,summary,round(elapsed,1),flush=True)
        except Exception as error:
            metadata.update(status="error",error=repr(error))
            raise
        finally:
            metadata["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(folder/"metadata.json",metadata)


if __name__=="__main__":
    main()
