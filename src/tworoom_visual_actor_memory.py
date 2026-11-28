"""Test recovery-selected memory for a control actor conditioned on recent RGB changes."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_certificate import PlantBound, evaluate, position
from tworoom_recovery import ALL_SEEDS, ROTATION, SEEDS, held_cases, path_to_goal
from tworoom_recovery_oracle import blocked
from tworoom_recovery_suite import set_speed, transform
from visual_actuator_context import ActionAdapter


PROBE=np.array([[.55,.15],[.55,.15],[.30,.25],[.20,.40],[.20,.40]],dtype=np.float32)


def features(before,current,goal,command,remaining):
    available=current.new_full((len(current),1),remaining/30.)
    return torch.cat((current,goal,goal-current,current-before,command.flatten(1),available),dim=-1)


def collect(base,scenes,args,seed,gain):
    rng=np.random.default_rng(seed)
    env=sv.make_env("tworoom")
    frames,control,expert,time_left,label=[],[],[],[],[]
    geometry=[]
    nominal=np.eye(2,dtype=np.float32) if gain is None else gain
    try:
        for i in range(len(scenes["episode"])):
            bridge.initialize(env,scenes,i,"tworoom")
            previous=sv.shown_frame(env).copy()
            last=PROBE
            if bridge.step(env,PROBE,gain):
                continue
            state=position(env)
            path=path_to_goal(env,nominal)
            if not path or len(path)>args.budget-sv.BLOCK:
                continue
            env._set_state(state.copy())
            bound=PlantBound.from_env(env)
            for j in range(0,len(path),sv.BLOCK):
                now=sv.shown_frame(env).copy()
                moves=np.asarray(path[j:j+sv.BLOCK],dtype=np.float32)
                padded=np.pad(moves,((0,sv.BLOCK-len(moves)),(0,0)))
                remaining=args.budget-sv.BLOCK-j
                local=min(remaining,len(path)-j+int(rng.integers(1,10)))
                critical=False
                if gain is None:
                    for direction in (-padded,.35*padded+.65*rng.uniform(-1,1,padded.shape)):
                        if blocked(env,bound,direction,local):
                            critical=True
                            break
                frames.extend((previous,now,scenes["frames"][i]))
                control.append(last)
                expert.append(padded.flatten())
                time_left.append(remaining/30.)
                label.append(critical)
                if gain is None:
                    geometry.append((int(scenes["episode"][i]),position(env),scenes["goal"][i],local))
                if bridge.step(env,moves,gain):
                    break
                previous,last=now,padded
    finally:
        env.close()
    encoded=torch.cat([sv.encode(base,frames[i:i+60],args.device) for i in range(0,len(frames),60)])
    before,current,goal=encoded.reshape(-1,3,encoded.shape[-1]).unbind(1)
    actions=torch.as_tensor(np.stack(control),device=args.device).flatten(1)
    left=torch.as_tensor(time_left,device=args.device,dtype=current.dtype)[:,None]
    x=torch.cat((current,goal,goal-current,current-before,actions,left),dim=-1)
    return (x,torch.as_tensor(np.stack(expert),device=args.device),torch.as_tensor(label,device=args.device)),geometry


def update(actor,new,memory,args,seed,reference=None):
    rng=torch.Generator(device=args.device).manual_seed(seed)
    opt=torch.optim.AdamW(actor.parameters(),lr=.001)
    for _ in range(args.updates):
        seq=torch.randint(len(new[0]),(64,),device=args.device,generator=rng)
        loss=nn.functional.mse_loss(actor(new[0][seq]),new[1][seq])
        if memory is not None:
            old=actor(memory[0])
            loss=loss+.5*nn.functional.mse_loss(old,memory[1])
            if reference is not None:
                with torch.no_grad():
                    prior=reference(memory[0])
                loss=loss+.25*nn.functional.mse_loss(old,prior)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def verify_probe(base,scenes,args,gain,physics):
    env=sv.make_env("tworoom")
    initial,arrived,confirmed=[],[],[]
    try:
        for i in range(len(scenes["episode"])):
            bridge.initialize(env,scenes,i,"tworoom",physics=physics)
            initial.append(sv.shown_frame(env).copy())
            arrived.append(bridge.step(env,PROBE,gain))
            if arrived[-1]:
                confirmed.append(True)
                continue
            path=path_to_goal(env,np.eye(2,dtype=np.float32) if gain is None else gain)
            confirmed.append(path is not None and len(path)<=args.budget-sv.BLOCK)
    finally:
        env.close()
    before=sv.encode(base,initial,args.device)
    goal=sv.encode(base,scenes["frames"],args.device)
    prefix=np.repeat(PROBE[None],len(initial),axis=0)
    return (prefix,arrived,before,None,goal,None,{}),confirmed


def decision(actor,center,scale,shared,args):
    before=shared[2]
    command=torch.as_tensor(shared[0],device=args.device)

    @torch.no_grad()
    def choose(_model,current,goal,_env,_bound,_eligible,t,_horizon):
        nonlocal before,command
        x=features(before,current,goal,command,args.budget-t)
        result=actor((x-center)/scale).view(len(current),sv.BLOCK,2)
        before,command=current,result
        return result

    return choose


@torch.no_grad()
def preview_priority(reference,preview,old,geometry,args):
    before=reference(old[0]).view(-1,sv.BLOCK,2).cpu().numpy()
    after=preview(old[0]).view(-1,sv.BLOCK,2).cpu().numpy()
    env=sv.make_env("tworoom")
    failures=[]
    try:
        for record,original,adapted in zip(geometry,before,after,strict=True):
            episode,start,goal,deadline=record
            env.reset(seed=episode,options={"state":start,"target_state":goal})
            bound=PlantBound.from_env(env)
            failures.append(blocked(env,bound,adapted,deadline) and not blocked(env,bound,original,deadline))
    finally:
        env.close()
    risk=torch.as_tensor(failures,device=args.device)
    target=old[1].view(-1,sv.BLOCK,2).cpu().numpy()
    increase=(np.square(after-target)-np.square(before-target)).mean((1,2))
    forecast=torch.as_tensor(increase,device=args.device)
    return risk,forecast


def trial(base,args,seed):
    slot=ALL_SEEDS.index(seed)
    cases,_=held_cases(seed,128,(38.,77.),True,generation_start=555000+5000*slot)
    old,geometry=collect(base,cases,args,seed+61,None)
    new,_=collect(base,cases,args,seed+93,ROTATION)
    center=old[0].mean(0)
    scale=old[0].std(0).clamp_min(.04)
    old=((old[0]-center)/scale,*old[1:])
    new=((new[0]-center)/scale,*new[1:])
    torch.manual_seed(seed)
    actor=nn.Sequential(nn.Linear(len(center),128),nn.GELU(),nn.Linear(128,64),nn.GELU(),
                        nn.Linear(64,sv.BLOCK*2),nn.Tanh()).to(args.device)
    update(actor,old,None,args,seed+651)
    rng=torch.Generator(device=args.device).manual_seed(seed+7287)
    order=torch.randperm(len(old[0]),device=args.device,generator=rng)
    priority=order[old[2][order]][:args.memory//2]
    if len(priority)<args.memory//2:
        raise RuntimeError(f"Too few certified replay decisions ({int(old[2].sum())})")
    selected=torch.cat((priority,order[~torch.isin(order,priority)][:args.memory-len(priority)]))
    storage={"uniform":tuple(x[order[:args.memory]] for x in old),"certified":tuple(x[selected] for x in old)}
    settings={"ft":(None,False),"er":(storage["uniform"],False),"certified":(storage["certified"],False),
              "distill":(storage["uniform"],True),"certified_distill":(storage["certified"],True)}
    fits={"frozen":actor}
    durations={}
    details={}
    if args.update_risk:
        began=time.perf_counter()
        preview=copy.deepcopy(actor)
        update(preview,new,None,args,seed+719)
        durations["ft"]=time.perf_counter()-began
        fits["ft"]=preview
        del settings["ft"]
        started=time.perf_counter()
        risk,increase=preview_priority(actor,preview,old,geometry,args)
        memory=args.memory//2
        risk_candidates=order[risk[order]]
        logical=torch.cat((risk_candidates,order[old[2][order] & ~risk[order]]))[:memory]
        predictive=increase.topk(memory).indices
        pools={}
        for key,priority in (("update_risk",logical),("forecast_priority",predictive)):
            indices=torch.cat((priority,order[~torch.isin(order,priority)][:args.memory-len(priority)]))
            pools[key]=indices
            settings[key]=(tuple(x[indices] for x in old),True)
        details={"risky_candidates":int(risk.sum()),"risky_selected":{key:int(risk[ids].sum()) for key,ids in pools.items()},
                 "preview_annotation_seconds":time.perf_counter()-started}
    for name,(replay,dense) in settings.items():
        model=copy.deepcopy(actor)
        began=time.perf_counter()
        update(model,new,replay,args,seed+719,actor if dense else None)
        fits[name]=model
        durations[name]=time.perf_counter()-began
    photos,_=held_cases(seed,args.trials,(38.,77.),True,generation_start=585000+5000*slot,budget=args.budget)
    mean=old[0].new_zeros(2)
    norm=old[0].new_ones(2)
    world=ActionAdapter(base,torch.eye(2,device=args.device),(mean,norm))
    outputs={name:{} for name in fits}
    reachable={}
    profiles=(("old",None,None),("new",ROTATION,None),("unseen",transform(45),lambda env:set_speed(env,.85)))
    for phase,gain,physics in profiles:
        shared,reachable[phase]=verify_probe(base,photos,args,gain,physics)
        for name,model in fits.items():
            choose=decision(model,center,scale,shared,args)
            result=evaluate(base,[world],photos,args,seed+902,args.budget,shared,gain=gain,physics=physics,directed=True,
                            controller=choose)
            if result["projection_errors"]:
                raise RuntimeError("The visual actor rollout exceeds the physical premise")
            outputs[name][phase]=result
    return {"methods":outputs,"candidates":len(old[0]),"critical":int(old[2].sum()),
            "buffer_critical":{k:int(data[2].sum()) for k,data in storage.items()},"durations":durations,
            "buffer_overlap":int(torch.isin(selected,order[:args.memory]).sum()),
            "probe_witness":reachable,"eval_episodes":photos["episode"].tolist(),
            "storage_bytes":sum(x.numel()*x.element_size() for x in storage["uniform"]),**details}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S41-tworoom-visual-actor-memory")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,choices=ALL_SEEDS,default=SEEDS[:2])
    parser.add_argument("--trials",type=int,default=24)
    parser.add_argument("--budget",type=int,default=30)
    parser.add_argument("--updates",type=int,default=480)
    parser.add_argument("--memory",type=int,default=16)
    parser.add_argument("--update-risk",action="store_true")
    args=parser.parse_args()
    args.task="tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("tworoom_visual_actor_memory.py","tworoom_recovery_oracle.py","tworoom_certificate.py","tworoom_recovery.py",
           "tworoom_recovery_suite.py","visual_two_probe.py","visual_actuator_context.py","visual_recovery_pipeline.py",
           "unseen_actuator.py","pusht_continual.py","pusht_data_bridge.py","pusht_witness.py","standard_visual.py",
           "protection.py","propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    plan="tworoom_visual_actor_preview" if args.update_risk else "tworoom_visual_actor_memory"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"torch":torch.__version__,
              "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        started=time.perf_counter()
        try:
            result=trial(base,args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{**result,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,{m:[sum(q[d]["success"]) for d in ("old","new","unseen")]
                        for m,q in result["methods"].items()},round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
