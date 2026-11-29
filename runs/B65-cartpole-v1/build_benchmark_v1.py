"""Create the fixed five-family dataset after native witness validation."""

import argparse
from collections import deque
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import acrobot_recovery as acro
import cartpole_set_distillation as cart
import pusht_data_bridge as bridge
import standard_visual as sv
from tworoom_geometry_gate import GEOMETRIES, configure
from tworoom_recovery import path_to_goal
from tworoom_recovery_suite import set_speed, transform


ROLE_NAMES = ("train","validation","test")
VISUAL_COUNTS = (96,48,128)
STATE_COUNTS = (256,128,256)
TASKS = ("cartpole","acrobot","tworoom","pusht","reacher")
FIVE_VISUAL_PROFILES = {"nominal":(0.,1.,0),"rotation_35":(35.,1.,0),"rotation_80":(80.,1.,0),
                        "gain_075":(0.,.75,0),"delay_2":(0.,1.,2),"delay_5":(0.,1.,5)}
ROOMS = {"base":(64,32,80),"horizontal":(32,16,16),"narrow_high":(0,0,16),"two_thick_doors":(0,0,16)}


def state_plant(task, values):
    magnitude,mass,gravity = values
    if task=="acrobot":
        return acro.environment(mass,magnitude)
    env = cart.cartpole.create(0.)
    env.force_mag *= magnitude
    env.masspole *= mass
    env.gravity *= gravity
    env.total_mass = env.masscart+env.masspole
    env.polemass_length = env.length*env.masspole
    return env


def state_settings(task):
    if task=="cartpole":
        return (3,4,5), {"nominal":(1.,1.,1.),"gain_075":(.75,1.,1.),"reversal":(-1.,1.,1.),
                         "pole_mass_150":(1.,1.5,1.),"gravity_120":(1.,1.,1.2),"reversal_mass":(-1.,1.5,1.2)}
    return (4,5,6), {"nominal":(1.,1.,1.),"torque_075":(.75,1.,1.),"reversal":(-1.,1.,1.),
                     "link_mass_130":(1.,1.3,1.),"reversal_mass":(-1.2,1.55,1.)}


def choices(task,env,starts,deadline):
    if task=="cartpole":
        return cart.bounds(env,starts,deadline)[0]
    return acro.peaks(env,starts,deadline)>1.


def construct(task,env,starts,deadline):
    feasible = choices(task,env,starts,deadline)
    alive = feasible.any(-1)
    states = starts.copy()
    plans = np.full((len(states),deadline),-1,dtype=np.int8)
    for t in range(deadline):
        ids = np.flatnonzero(alive)
        if not len(ids):
            break
        action = feasible[ids].argmax(-1)
        plans[ids,t] = action
        if task=="cartpole":
            states[ids] = cart.reach.advance(env,states[ids],cart.FORCES[action])
        else:
            states[ids] = acro.advance(env,states[ids],action)
            alive[ids] &= acro.height(states[ids])<=1
        live = np.flatnonzero(alive)
        if t+1<deadline and len(live):
            feasible[live] = choices(task,env,states[live],deadline-t-1)
            if not feasible[live].any(-1).all():
                raise RuntimeError("A physically admissible action lost the constructed witness")
    return plans


def native_state_check(task,env,q,plan):
    if task=="cartpole":
        cart.vd.restore("cartpole",env,q)
        magnitude = env.force_mag
        try:
            for a in plan:
                force = cart.FORCES[a]
                env.force_mag = abs(force)*magnitude
                if env.step(int(force>=0.))[2]:
                    return False
            return True
        finally:
            env.force_mag = magnitude
    env.state = q.copy()
    return any(env.step(int(a))[2] for a in plan)


def exact_split(task,role,n):
    role_index = ROLE_NAMES.index(role)
    family = TASKS.index(task)
    seed = 16133011+role_index*257+family*3001
    rng = np.random.default_rng(seed)
    horizons,variants = state_settings(task)
    nominal = state_plant(task,variants["nominal"])
    try:
        if task=="cartpole":
            states = cart.cartpole.initial(10000,rng)
            history = {}
        else:
            states,prior,issued = acro.sample(nominal,20000,seed)
            history = {"prior_state":prior,"prior_action":issued}
        admissible = choices(task,nominal,states,horizons[-1]).sum(-1)
        groups = (np.flatnonzero((admissible>0)&(admissible<(5 if task=="cartpole" else 3))),
                  np.flatnonzero(admissible==(5 if task=="cartpole" else 3)))
        if len(groups[0])<n//2 or len(groups[1])<n-n//2:
            raise RuntimeError(f"Insufficient witnessed exact boundary states for {task}/{role}")
        rows = rng.permutation(np.r_[rng.choice(groups[0],n//2,replace=False),rng.choice(groups[1],n-n//2,replace=False)])
        data = {"episode":seed*1000+np.arange(n),"start":states[rows],"stratum":(admissible[rows]<(5 if task=="cartpole" else 3)),
                **{k:v[rows] for k,v in history.items()}}
    finally:
        nominal.close()
    actions = 5 if task=="cartpole" else 3
    valid = np.zeros((n,len(variants),len(horizons),actions),dtype=bool)
    witnesses = np.full((n,len(variants),len(horizons),max(horizons)),-1,dtype=np.int8)
    checks = 0
    for j,settings in enumerate(variants.values()):
        env = state_plant(task,settings)
        try:
            check = cart.verify if task=="cartpole" else acro.verify
            check(env,seed+71)
            for k,deadline in enumerate(horizons):
                start = data["start"]
                valid[:,j,k] = choices(task,env,start,deadline)
                plan = construct(task,env,start,deadline)
                witnesses[:,j,k,:deadline] = plan
                for i in np.flatnonzero(valid[:,j,k].any(-1)):
                    if not native_state_check(task,env,start[i],plan[i][plan[i]>=0]):
                        raise RuntimeError(f"Exact first-action witness did not replay {task}/{role}/{j}/{k}/{i}")
                    checks += 1
        finally:
            env.close()
    return {**data,"profiles":np.array(list(variants)),"configurations":json.dumps(variants),"deadlines":np.array(horizons),
            "viable_first_action":valid,"witness_actions":witnesses,"native_replays":checks}


def pad_image(images):
    data = np.zeros((len(images),max(map(len,images))),dtype=np.uint8)
    for i,raw in enumerate(images):
        data[i,:len(raw)] = np.frombuffer(raw,dtype=np.uint8)
    return data,np.asarray([len(raw) for raw in images])


def encoded_frame(frame):
    stream = io.BytesIO()
    Image.fromarray(frame).save(stream,format="PNG",compress_level=3)
    return stream.getvalue()


def visual_plant(env,task,name):
    if name=="block_mass_const_inertia_150":
        env.block.mass *= 1.5
    elif name=="friction_065":
        for shape in env.space.shapes:
            if shape.body in (env.agent,env.block):
                shape.friction = .65
    elif name=="link_mass_130":
        import mujoco
        physics = env.env.physics
        id_ = physics.model.name2id("hand","body")
        qpos,qvel = physics.data.qpos.copy(),physics.data.qvel.copy()
        original_mass = physics.model.body_mass[id_].copy()
        original_inertia = physics.model.body_inertia[id_].copy()
        physics.model.body_mass[id_] *= 1.3
        physics.model.body_inertia[id_] *= 1.3
        mujoco.mj_setConst(physics.model.ptr,physics.data.ptr)
        env.set_state(qpos=qpos,qvel=qvel)
        return id_,original_mass,original_inertia
    return None


def source_witness(env,task,data,i,profile,settings):
    bridge.initialize(env,data,i,task)
    if bridge.reached(env,task,sv.observation(env,task),data["goal"][i]):
        return 0,None
    angle,gain,delay = settings
    matrix = transform(angle)*gain
    original = data["commands"][i]
    issued = np.zeros((50,2),dtype=np.float32)
    issued[:len(original)] = (original@np.linalg.inv(matrix).T).clip(-1,1)
    queue = deque(np.zeros((delay,2),dtype=np.float32))
    changed = visual_plant(env,task,profile)
    try:
        for t,command in enumerate(issued,1):
            queue.append(command)
            if bridge.step(env,[queue.popleft()],matrix):
                return t,issued
    finally:
        if changed is not None:
            import mujoco
            physics = env.env.physics
            id_,mass,inertia = changed
            physics.model.body_mass[id_] = mass
            physics.model.body_inertia[id_] = inertia
            mujoco.mj_setConst(physics.model.ptr,physics.data.ptr)
    return -1,issued


def external_split(task,role,n,source):
    bundle = Path(source)/f"{role}.npz"
    with np.load(bundle,allow_pickle=False) as archive:
        data = dict(archive)
    if task=="reacher":
        data["goal"] = data["goal"][:,:2]
    for key in ("images","sizes","commands","start","goal","episode","step","stratum"):
        if len(data[key])!=len(data["episode"]):
            raise ValueError(f"Invalid public window field {key}")
    if role!="train" and data["previously_used_project"].any():
        raise RuntimeError("Historical source overlap in held role")
    env = sv.make_env(task)
    try:
        base = [source_witness(env,task,data,i,"nominal",FIVE_VISUAL_PROFILES["nominal"])[0]
                for i in range(len(data["episode"]))]
        available = np.flatnonzero(np.asarray(base)>0)
        chosen = []
        for k in range(3):
            quota = n//3+int(k<n%3)
            chosen.extend(available[data["stratum"][available]==k][:quota].tolist())
        chosen.extend(available[~np.isin(available,chosen)][:n-len(chosen)].tolist())
        if len(chosen)!=n:
            raise RuntimeError(f"Only {len(chosen)}/{n} nominal witnesses in {task}/{role}")
        variants = dict(FIVE_VISUAL_PROFILES)
        specialized = ("block_mass_const_inertia_150","friction_065") if task=="pusht" else ("link_mass_130",)
        variants.update({name:(0.,1.,0) for name in specialized})
        times = np.full((n,len(variants)),-1,dtype=int)
        issued = np.zeros((n,len(variants),50,2),dtype=np.float32)
        for j,(profile,opts) in enumerate(variants.items()):
            for k,i in enumerate(chosen):
                actual,commands = source_witness(env,task,data,i,profile,opts)
                times[k,j] = actual
                if commands is not None:
                    issued[k,j] = commands
            print(task,role,profile,int((times[:,j]>0).sum()),flush=True)
        fields = {key:data[key][chosen] for key in ("images","sizes","commands","start","goal","episode","step",
                                                     "stratum","previously_used_project","source_row")}
        return {**fields,"profiles":np.array(list(variants)),"configurations":json.dumps(variants),"deadlines":[25,35,50],
                "witness_steps":times,"witness_actions":issued,"candidate_count":len(base),
                "candidate_nominal_witnesses":len(available),"source_uri":data["source_uri"],"lance_version":data["lance_version"],
                "candidate_sha256":hashlib.sha256(bundle.read_bytes()).hexdigest()}
    finally:
        env.close()


def room_role(role):
    role_index = ROLE_NAMES.index(role)
    seed = 17000317+role_index*100000
    variants = {"nominal":(0,1.),"rotation_35":(35,1.),"rotation_80":(80,1.),"speed_075":(0,.75),"combined":(60,.75)}
    rng = np.random.default_rng(seed)
    env = sv.make_env("tworoom")
    data = {k:[] for k in ("episode","start","goal","images","layout","witness_steps","witness_actions")}
    try:
        for group,(name,counts) in enumerate(ROOMS.items()):
            threshold = counts[role_index]
            shape = GEOMETRIES[name]
            normal = 0 if shape[0]==1 else 1
            collected = 0
            for i in range(10*threshold):
                stamp = seed+group*10000+i
                direction = rng.choice((-1.,1.))
                door = rng.choice(shape[2])
                q,goal = np.empty(2,dtype=np.float32),np.empty(2,dtype=np.float32)
                q[normal] = 112-direction*rng.uniform(24,34)
                goal[normal] = 112+direction*rng.uniform(25,36)
                q[1-normal],goal[1-normal] = door+rng.uniform(-15,15,2)
                lengths,plans = [],[]
                goal_image = None
                for angle,scale in variants.values():
                    env.reset(seed=stamp)
                    configure(env,shape)
                    env._set_state(q.copy())
                    env._set_goal_state(goal.copy())
                    set_speed(env,scale)
                    if goal_image is None:
                        goal_image = encoded_frame(env._target_img.permute(1,2,0).numpy())
                    observed = path_to_goal(env,transform(angle))
                    lengths.append(-1 if not observed else len(observed))
                    plan = np.zeros((40,2),dtype=np.float32)
                    if observed:
                        plan[:len(observed)] = observed
                    plans.append(plan)
                if lengths[0]<=0:
                    continue
                for key,val in zip(data,(stamp,q,goal,goal_image,name,lengths,plans),strict=True):
                    data[key].append(val)
                collected += 1
                if collected==threshold:
                    break
            if collected!=threshold:
                raise RuntimeError(f"Insufficient witnessed scene shapes {role}/{name}: {collected}/{threshold}")
    finally:
        env.close()
    frames,sizes = pad_image(data.pop("images"))
    return {**{k:np.asarray(v) for k,v in data.items()},"profiles":np.array(list(variants)),"configurations":json.dumps(variants),
            "deadlines":[15,25,40],"images":frames,"sizes":sizes,"layout_configurations":json.dumps(GEOMETRIES),
            "source_seed":seed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--output",type=Path,default=Path("bench/v1"))
    p.add_argument("--source",type=Path)
    args = p.parse_args()
    if args.task in ("pusht","reacher") and args.source is None:
        p.error("An official candidate source is required")
    torch.set_num_threads(2)
    output = args.output/args.task
    output.mkdir(parents=True,exist_ok=False)
    calibration = {}
    for i,role in enumerate(ROLE_NAMES):
        if args.task in ("cartpole","acrobot"):
            row = exact_split(args.task,role,STATE_COUNTS[i])
        elif args.task=="tworoom":
            row = room_role(role)
        else:
            row = external_split(args.task,role,VISUAL_COUNTS[i],args.source)
        if args.task not in ("cartpole","acrobot") and role=="train":
            if args.task=="tworoom":
                controls = np.concatenate([v[:t] for v,t in zip(row["witness_actions"][:,0],row["witness_steps"][:,0],strict=True)])
            else:
                controls = row["commands"].reshape(-1,2)
            calibration = {"norm_mean":controls.mean(0),"norm_std":controls.std(0).clip(.05),"norm_count":len(controls)}
        path = output/f"{role}.npz"
        np.savez_compressed(path,**row,**calibration)
        print(args.task,role,len(row["episode"]),hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__ == "__main__":
    main()
