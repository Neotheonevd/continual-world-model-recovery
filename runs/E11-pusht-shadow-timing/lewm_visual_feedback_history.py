"""Compare shared physical feedback history with state-only visual planning."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import lewm_visual_conditional_replay as visual
import pusht_continual as replay
import pusht_data_bridge as bridge
import standard_visual as sv
from run import write_json


def history_rollout(model, observed, controls, previous, issued):
    if previous.shape[1]==0:
        return sv.rollout(model,observed,controls)
    count,samples,horizon,width = controls.shape
    k = previous.shape[1]
    past = torch.cat((previous,observed[:,None]),dim=1)
    past = past[:,None].expand(-1,samples,-1,-1).reshape(count*samples,k+1,-1)
    commands = issued[:,None].expand(-1,samples,-1,-1)
    merged = torch.cat((commands,controls),dim=2).reshape(count*samples,k+horizon,width)
    moves = model.action_encoder(merged)
    forecasts = []
    for step in range(horizon):
        end = k+step+1
        result = model.predict(past,moves[:,end-past.shape[1]:end])[:,-1:]
        forecasts.append(result.reshape(count,samples,1,-1))
        past = torch.cat((past,result),dim=1)[:,-3:]
    return torch.cat(forecasts,dim=2)


def plan(model, observed, goal, args, seed, stats, horizon, frames, history):
    def rollout(current,start,actions):
        return history_rollout(current,start,actions,frames,history)

    rng = torch.Generator(device=args.device).manual_seed(seed)
    normalized = bridge.cem(model,observed,goal,args.samples,args.rounds,rng,horizon=horizon,rollout=rollout)
    return sv.decode_actions(normalized,*stats)


def evaluate(base, model, data, args, profile, stats, seed, use_history):
    goals = visual.batch_encode(base,data["frames"],args.device)
    hits = []
    for offset in range(0,len(goals),args.parallel):
        indices = range(offset,min(offset+args.parallel,len(goals)))
        targets = goals[indices.start:indices.stop]
        plants = [visual.Plant(args.task,data,index,profile) for index in indices]
        previous,issued = [],[]
        try:
            for tick in range(0,50,sv.BLOCK):
                if all(p.hit for p in plants):
                    break
                observed = visual.batch_encode(base,[sv.shown_frame(p.env) for p in plants],args.device)
                context = min(len(previous),2) if use_history else 0
                past_frames = torch.stack(previous[-context:],dim=1) if context else observed[:,None][:,:0]
                past_actions = torch.stack(issued[-context:],dim=1) if context else observed.new_empty((len(observed),0,10))
                commands = plan(base if tick==0 else model,observed,targets,args,seed*7813+offset*101+tick,
                                stats,min(5,(50-tick)//sv.BLOCK),past_frames,past_actions)[:,0]
                for plant,block in zip(plants,commands.cpu().numpy(),strict=True):
                    plant.execute(block)
                previous.append(observed)
                issued.append(((commands-stats[0])/stats[1]).flatten(1))
            hits.extend(p.hit for p in plants)
        finally:
            for plant in plants:
                plant.env.close()
    return hits


def correction_timing(base,model,data,args,profile,stats,seed):
    goals = visual.batch_encode(base,data["frames"],args.device)
    rates = {"early":{"hit":[],"rollout_steps":0},"late":{"hit":[],"rollout_steps":0}}
    shared = argparse.Namespace(**{**vars(args),"samples":160,"rounds":16})
    schedules = (("early",5,96),("late",25,224))
    if args.shadow_timing_audit:
        schedules = (("early",5,96),("late",25,96))
    caps = {draws*10*sum(min(5,(50-t)//5) for t in range(5 if args.shadow_timing_audit else first,50,5))
            for _,first,draws in schedules}
    if len(caps)!=1:
        raise ValueError("The control schedules have different total search allowances")
    shared_steps = 0
    for offset in range(0,len(goals),args.parallel):
        indices = range(offset,min(offset+args.parallel,len(goals)))
        targets = goals[indices.start:indices.stop]
        saved = None
        for arm,first,draws in schedules:
            search_start = 5 if args.shadow_timing_audit else first
            plants = [visual.Plant(args.task,data,index,profile) for index in indices]
            options = argparse.Namespace(**{**vars(args),"samples":draws,"rounds":10})
            try:
                if saved is None:
                    images = [sv.shown_frame(p.env) for p in plants]
                    observed = visual.batch_encode(base,images,args.device)
                    saved = visual.planner(base,observed,targets,shared,seed*20173+offset,stats,5)
                    shared_steps += len(plants)*shared.samples*shared.rounds*5
                for p,plan in zip(plants,saved,strict=True):
                    p.execute(plan[:search_start])
                for t in range(search_start,50,5):
                    if not args.shadow_timing_audit and all(p.hit for p in plants):
                        break
                    observed = visual.batch_encode(base,[sv.shown_frame(p.env) for p in plants],args.device)
                    horizon = min(5,(50-t)//5)
                    actions = visual.planner(model,observed,targets,options,seed*43867+offset*107+t,stats,horizon)
                    physical = saved[:,t:t+5] if t<first else actions[:,:5]
                    for p,plan in zip(plants,physical,strict=True):
                        p.execute(plan)
                    rates[arm]["rollout_steps"] += len(plants)*draws*options.rounds*horizon
                rates[arm]["hit"].extend(p.hit for p in plants)
            finally:
                for p in plants:
                    p.env.close()
    for first,second in zip(rates["early"]["hit"],rates["late"]["hit"],strict=True):
        if (0<first<=5 or 0<second<=5) and first!=second:
            raise ValueError("The matched first five steps led to different physical results")
    return {**rates,"common_rollout_steps":shared_steps,"additional_cap_per_scene":caps.pop()}


def trial(base, train, validation, args, seed):
    stats = tuple(torch.as_tensor(train[k],device=args.device,dtype=torch.float32) for k in ("norm_mean","norm_std"))
    old = visual.collect(base,train,args,"nominal",stats)
    fresh = visual.collect(base,train,args,args.profile,stats)
    if args.timing_audit or args.shadow_timing_audit:
        model = deepcopy(base)
        replay.train(model,fresh,old,"mir",args,seed+1253)
        return {"timing":{p:correction_timing(base,model,validation,args,p,stats,seed)
                          for p in ("nominal",args.profile)},"episodes":validation["episode"].tolist()}
    old_validation = visual.collect(base,validation,args,"nominal",stats)
    new_validation = visual.collect(base,validation,args,args.profile,stats)
    started = time.perf_counter()
    bank = visual.branch_bank(base,train,args,stats,seed)
    labeling_seconds = time.perf_counter()-started
    outcomes,losses = {},{}
    for method in ("frozen","mir","terminal","conditional"):
        model = base if method=="frozen" else deepcopy(base)
        extra = visual.WitnessDistillation(base,bank,args,seed,method=="conditional") if method in ("terminal","conditional") else None
        if method!="frozen":
            replay.train(model,fresh,old,"mir",args,seed+1253,additional_loss=extra)
        losses[method] = {"old":replay.loss_on(model,old_validation),"new":replay.loss_on(model,new_validation)}
        for name,use_history in (("single",False),("feedback",True)):
            outcomes.setdefault(name,{})[method] = {
                "old_hit":evaluate(base,model,validation,args,"nominal",stats,seed,use_history),
                "new_hit":evaluate(base,model,validation,args,args.profile,stats,seed,use_history),
            }
    return {"methods":outcomes,"losses":losses,"episodes":validation["episode"].tolist(),
            "branches":{"hit":bank[3].cpu().tolist(),"labeling_seconds":labeling_seconds,"env_steps":bank[5]}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--task",choices=("pusht","reacher"),required=True)
    p.add_argument("--profile",choices=("rotation_35","gain_075","delay_2"),default="rotation_35")
    p.add_argument("--seeds",nargs="+",type=int,default=(4201,4211))
    p.add_argument("--data",type=Path,default=Path("bench/v1"))
    p.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--samples",type=int,default=96)
    p.add_argument("--rounds",type=int,default=10)
    p.add_argument("--parallel",type=int,default=8)
    p.add_argument("--anchors",type=int,default=16)
    p.add_argument("--candidates",type=int,default=6)
    p.add_argument("--updates",type=int,default=64)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--branch-batch",type=int,default=5)
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--weight",type=float,default=.2)
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--timing-audit",action="store_true",help="Match the total latent-transition budget across two correction schedules")
    timing.add_argument("--shadow-timing-audit",action="store_true",help="Match every search call and withhold the late arm's first four replans")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest = (args.data/"MANIFEST.json").read_bytes()
    spec = json.loads(manifest)["tasks"][args.task]
    sets = {}
    for role in ("train","validation"):
        info = spec["splits"][role]
        path = args.data/info["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=info["sha256"]:
            raise ValueError(f"Frozen {role} hash mismatch")
        sets[role] = bridge.load_windows(path)
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in (Path(__file__).name,*visual.SOURCES):
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    plan = "lewm_visual_equal_budget_timing" if args.timing_audit else "lewm_visual_feedback_history"
    if args.shadow_timing_audit:
        plan = "lewm_visual_shadow_timing"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    base = sv.load_model(args.bundle,args.task,args.device)
    for seed in args.seeds:
        output = root/str(seed)
        output.mkdir()
        config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        write_json(output/"config.json",{**config,"seed":seed,"manifest_sha256":hashlib.sha256(manifest).hexdigest()})
        meta = {"sources":sources,"started":datetime.now(timezone.utc).isoformat(),"status":"running","command":sys.argv}
        write_json(output/"metadata.json",meta)
        start = time.perf_counter()
        try:
            result = trial(base,sets["train"],sets["validation"],args,seed)
            write_json(output/"metrics.json",{**result,"seconds":time.perf_counter()-start})
            meta["status"] = "ok"
            if args.timing_audit or args.shadow_timing_audit:
                print(args.task,seed,{p:{m:np.count_nonzero(data[m]["hit"]) for m in ("early","late")}
                                      for p,data in result["timing"].items()},flush=True)
            else:
                for name,methods in result["methods"].items():
                    print(args.task,seed,name,{key:(np.count_nonzero(value["old_hit"]),np.count_nonzero(value["new_hit"]))
                                              for key,value in methods.items()},flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(output/"metadata.json",meta)


if __name__ == "__main__":
    main()
