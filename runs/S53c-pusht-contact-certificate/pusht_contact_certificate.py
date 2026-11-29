"""Audit a continuous-action, no-contact impossibility bound in native PushT."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import inspect
from pathlib import Path
import sys
import time

import numpy as np
import pymunk
import torch

import external_recovery_witnesses as previous
import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from visual_actuator_context import ActionAdapter


TOLERANCE = .005
SOURCES = ("pusht_contact_certificate.py", "external_recovery_witnesses.py", "pusht_continual.py",
           "pusht_data_bridge.py", "visual_two_probe.py", "visual_actuator_context.py", "standard_visual.py",
           "tworoom_recovery.py", "visual_recovery_pipeline.py", "unseen_actuator.py", "pusht_witness.py",
           "protection.py", "propagation.py", "run.py")


def boxes(shapes):
    return np.array([(s.bb.left,s.bb.bottom,s.bb.right,s.bb.top) for s in shapes],dtype=float).reshape(-1,4)


def disjoint(lower, upper, obstacles):
    return np.all(((upper < obstacles[:,:2]-TOLERANCE) | (lower > obstacles[:,2:]+TOLERANCE)).any(axis=1))


def motion(env, remaining, commands=None):
    """Exact coordinate intervals of the kinematic PD-controlled center."""
    position = np.asarray(env.agent.position,dtype=float).copy()
    velocity = np.asarray(env.agent.velocity,dtype=float).copy()
    position_weight = np.zeros(remaining)
    velocity_weight = np.zeros(remaining)
    decay = 1-env.k_v*env.dt
    gain = env.k_p*env.dt
    steps = int(1/(env.dt*env.control_hz))
    for i in range(remaining):
        anchor = position.copy()
        anchor_weight = position_weight.copy()
        for _ in range(steps):
            velocity = decay*velocity+gain*(anchor-position)
            velocity_weight = decay*velocity_weight+gain*(anchor_weight-position_weight)
            velocity_weight[i] += gain*env.action_scale
            position += env.dt*velocity
            position_weight += env.dt*velocity_weight
            if commands is None:
                spread = np.abs(position_weight).sum()
                yield position-spread,position+spread
            else:
                exact = position+position_weight@commands
                yield exact,exact


def qualify_plant(env):
    agents = [s for s in env.space.shapes if s.body is env.agent]
    blocks = [s for s in env.space.shapes if s.body is env.block]
    walls = [s for s in env.space.shapes if s.body is env.space.static_body]
    if (not env.relative or env.space.damping!=0. or tuple(env.space.gravity)!=(0.,0.)
        or len(agents)!=1 or not isinstance(agents[0],pymunk.Circle) or tuple(agents[0].offset)!=(0.,0.)
        or env.agent.body_type!=pymunk.Body.KINEMATIC or tuple(env.agent.center_of_gravity)!=(0.,0.)
        or env.block.body_type!=pymunk.Body.DYNAMIC or not blocks or len(walls)!=4
        or len(agents)+len(blocks)+len(walls)!=len(env.space.shapes) or len(env.space.constraints)
        or not all(isinstance(s,pymunk.Segment) for s in walls)
        or not (0.<env.k_p*env.dt**2<1. and 0.<env.k_v*env.dt<1.)):
        raise RuntimeError("PushT physics differs from the qualified zero-damping contact model")
    return agents[0].radius,blocks,boxes(walls)


def polygon_projections(shapes):
    if not all(isinstance(s,pymunk.Poly) for s in shapes):
        raise RuntimeError("Convex separation requires polygonal block shapes")
    projections = []
    for shape in shapes:
        vertices = np.array([shape.body.local_to_world(v) for v in shape.get_vertices()])
        edge = np.roll(vertices,-1,axis=0)-vertices
        normals = np.column_stack((-edge[:,1],edge[:,0]))
        normals /= np.linalg.norm(normals,axis=1,keepdims=True)
        axes = np.concatenate((np.eye(2),normals),axis=0)
        points = vertices@axes.T
        projections.append((axes,points.min(0)-shape.radius,points.max(0)+shape.radius))
    return projections


def polygon_disjoint(lo,hi,radius,projections):
    middle, half = .5*(lo+hi), .5*(hi-lo)
    for axes,poly_lo,poly_hi in projections:
        center = axes@middle
        extent = np.abs(axes)@half + radius
        if not ((center+extent < poly_lo-TOLERANCE) | (center-extent > poly_hi+TOLERANCE)).any():
            return False
    return True


def certified(env, goal, remaining, plant, convex):
    radius, shapes, walls = plant
    state = env._get_obs()
    block_distance = np.linalg.norm(state[2:4]-goal[2:4])
    angle_gap = abs((state[4]-goal[4]+np.pi)%(2*np.pi)-np.pi)
    if not (block_distance > 20+TOLERANCE or angle_gap > np.pi/9+TOLERANCE):
        return False
    if (env.n_contact_points or tuple(env.block.velocity)!=(0.,0.) or env.block.angular_velocity!=0.
        or tuple(env.block.force)!=(0.,0.) or env.block.torque!=0. or tuple(env.agent.force)!=(0.,0.)):
        return False
    block = boxes(shapes)
    if not all(disjoint(s[:2],s[2:],walls) for s in block):
        return False
    if convex:
        projections = polygon_projections(shapes)

        def separated(lo,hi):
            return polygon_disjoint(lo,hi,radius,projections)
    else:
        def separated(lo,hi):
            return disjoint(lo-radius,hi+radius,block)
    pusher = np.asarray(env.agent.position)
    if not separated(pusher,pusher):
        return False
    for low,high in motion(env,remaining):
        if not separated(low,high):
            return False
    return True


def recurrence_check(env, scene, rng):
    error, tested = 0.,0
    for i in range(len(scene["episode"])):
        bridge.initialize(env,scene,i,"pusht")
        qualify_plant(env)
        for _ in range(8):
            command = rng.uniform(-1,1,2)
            expected,_ = list(motion(env,1,command[None]))[-1]
            env.step(command)
            error = max(error,float(np.max(abs(np.asarray(env.agent.position)-expected))))
            tested += 1
    if tested==0 or error>1e-5:
        raise RuntimeError(f"Free-motion validation failed in {tested} steps: {error}")
    return {"steps":tested,"max_absolute_pusher_error":error}


def challenged(env, scene, i, route, stamp, count, rng):
    worst = 0.
    for j in range(count):
        bridge.initialize(env,scene,i,"pusht")
        if bridge.step(env,route[:stamp]):
            raise RuntimeError("Certified prefix already completed the goal")
        pose = env._get_obs()[2:5].copy()
        random_controls = rng.uniform(-1,1,(len(route)-stamp,2))
        if j < 4:
            random_controls[:] = [(j%2)*2-1,(j//2)*2-1]
        for control in random_controls:
            if j==4:
                control = np.clip((np.asarray(env.block.position)-np.asarray(env.agent.position))/40,-1,1)
            if bridge.step(env,[control]):
                raise RuntimeError("A challenge contradicted the PushT certificate")
            worst = max(worst,float(np.max(abs(pose-env._get_obs()[2:5]))))
    if worst>1e-5:
        raise RuntimeError(f"Block moved despite non-contact certificate by {worst}")
    return worst


def audit(env, scene, routes, args, rng, *, challenge=False):
    outcomes, early, worst = [],[],0.
    for i,route in enumerate(routes):
        bridge.initialize(env,scene,i,"pusht")
        plant = qualify_plant(env)
        first, success = None,None
        for t in range(len(route)+1):
            remaining = len(route)-t
            if (first is None and 0<remaining<=args.certificate_horizon
                and certified(env,scene["goal"][i],remaining,plant,args.convex_separation)):
                first = t
            if remaining and bridge.step(env,[route[t]]):
                if first is not None:
                    raise RuntimeError("The original trajectory contradicted a PushT certificate")
                success = t+1
                break
        if first is not None and challenge:
            worst = max(worst,challenged(env,scene,i,route,first,args.challenges,rng))
        outcomes.append(success)
        early.append(first)
    return {"success_step":outcomes,"first_certificate":early,"max_challenge_block_motion":worst}


def trial(base, scene, training, args, seed):
    env = sv.make_env("pusht")
    rng = np.random.default_rng(seed+751)
    try:
        envelope_check = recurrence_check(env,scene,rng)
        source_reference = audit(env,scene,scene["commands"],args,rng)
        stats = tuple(torch.as_tensor(scene[key],device=args.device) for key in ("norm_mean","norm_std"))
        memory = pc.record(base,stats,training,"memory",None,args.device,args.task)
        newest = pc.record(base,stats,training,"train_0",previous.ROTATION,args.device,args.task)
        fine_tuned = copy.deepcopy(base)
        pc.train(fine_tuned,newest,memory,"ft",args,seed+127)
        goal = sv.encode(base,scene["frames"],args.device)
        identity = torch.eye(2,device=args.device)
        result = {"original":source_reference}
        for method, model in (("frozen",base),("ft",fine_tuned)):
            wrapped = ActionAdapter(model,identity,stats)
            success, routes = previous.execute(base,wrapped,scene,args,seed+17,goal)
            row = audit(env,scene,routes,args,rng,challenge=method=="ft")
            if success != [int(x is not None) for x in row["success_step"]]:
                raise RuntimeError("Replayed control success does not match the visual rollout")
            result[method] = row
        return {"checks":envelope_check,"methods":result,"episodes":scene["episode"].tolist(),
                "native_environment_sha256":hashlib.sha256(Path(inspect.getfile(type(env))).read_bytes()).hexdigest()}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",type=int,nargs="+",default=previous.SEEDS)
    parser.add_argument("--samples",type=int,default=160)
    parser.add_argument("--rounds",type=int,default=16)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--updates",type=int,default=110)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--lr",type=float,default=.00035)
    parser.add_argument("--challenges",type=int,default=12)
    parser.add_argument("--certificate-horizon",type=int,default=12)
    parser.add_argument("--convex-separation",action="store_true")
    args = parser.parse_args()
    args.task = "pusht"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in SOURCES:
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/pusht_contact_certificate.md").read_bytes())
    base = sv.load_model(args.bundle,args.task,args.device)
    for seed in args.seeds:
        part = root/str(seed)
        part.mkdir()
        eval_path = args.bundle/args.task/"novel_eval"/f"{seed}.npz"
        train_path = args.bundle/args.task/"novel_train"/f"{seed}.npz"
        scene = bridge.load_windows(eval_path)
        training = pc.load(train_path)
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed,
                                      "eval_sha256":hashlib.sha256(eval_path.read_bytes()).hexdigest(),
                                      "train_sha256":hashlib.sha256(train_path.read_bytes()).hexdigest()})
        meta = {"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
                "command":sys.argv,"torch":torch.__version__,
                "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        start = time.perf_counter()
        try:
            row = trial(base,scene,training,args,seed)
            write_json(part/"metrics.json",{**row,"seconds":time.perf_counter()-start})
            meta["status"] = "ok"
            print(seed,row["checks"],{m:(sum(t is not None for t in v["success_step"]),
                                          sum(t is not None for t in v["first_certificate"]))
                                     for m,v in row["methods"].items()},flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__ == "__main__":
    main()
