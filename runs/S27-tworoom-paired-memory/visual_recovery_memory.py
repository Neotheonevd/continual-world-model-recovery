"""Select a compact replay buffer using verified deadlines in a visual world model."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pusht_continual as pc
import pusht_data_bridge as bridge
from recovery_preserving_update import check_evaluation, planner_prefixes
from run import write_json
import standard_visual as sv
from tworoom_certificate import PlantBound, evaluate, position
from tworoom_recovery import SEEDS, held_cases, training_set
from tworoom_recovery_suite import set_speed, transform
from visual_actuator_context import ActionAdapter, evidence, fit, prepare_starts
from visual_two_probe import choose, cutoff


def memory_candidates(base, preview, stats, args, seed):
    offset=150000+5000*SEEDS.index(seed)
    scenes, lengths = held_cases(seed,96,(38.,77.),True,generation_start=offset,gains=(None,),budget=25,return_commands=True)
    rng = np.random.default_rng(seed+4201)
    env = sv.make_env("tworoom")
    images, replay, counterfactual, critical = [], [], [], []
    simulated_steps = 0
    try:
        for i in range(len(lengths)):
            bridge.initialize(env,scenes,i,"tworoom")
            images.append(sv.shown_frame(env).copy())
        starts=sv.encode(base,images,args.device)
        goals=sv.encode(base,scenes["frames"],args.device)
        # Vary tightness within the same layout distribution.
        if args.paired:
            deadlines = [max(7,n[0])+int(rng.integers(0,2)) for n in lengths]
            horizons = [min(5,max(2,(d+4)//5)) for d in deadlines]
        else:
            horizons = [min(5,max(2,(n[0]+4)//5)+int(rng.integers(0,2))) for n in lengths]
            deadlines = [h*sv.BLOCK for h in horizons]
        plausible = planner_prefixes(preview,starts,goals,horizons,args,seed+8121)
        for i, (positive,) in enumerate(scenes["witness_commands"]):
            begin = scenes["start"][i]
            goal = scenes["goal"][i]
            deadline = deadlines[i]
            positive = np.asarray(positive,dtype=np.float32)
            guide = np.pad(positive,((0,max(0,20-len(positive))),(0,0)))[:20]
            first_away = (begin-goal)/max(1.,float(np.max(abs(begin-goal))))
            firsts = list(plausible[i][:5])
            if not args.paired:
                firsts.append(np.repeat(first_away[None],sv.BLOCK,axis=0))
            fragile = False
            worst = -np.inf
            toward_deadline = None
            for first in firsts:
                bridge.initialize(env,scenes,i,"tworoom")
                arrived = bridge.step(env,first)
                simulated_steps += sv.BLOCK
                bound = PlantBound.from_env(env)
                estimate = bound.directed_distance(position(env),goal)
                if estimate>worst:
                    worst,toward_deadline = estimate,first
                if not arrived and estimate > deadline-sv.BLOCK+1e-4:
                    fragile = True
                    if not args.paired:
                        break
            critical.append(fragile)
            replay.append(guide)
            if args.paired:
                counterfactual.append(np.concatenate((toward_deadline,guide[sv.BLOCK:])))
    finally:
        env.close()
    branches = 2 if args.paired else 1
    data={f"buffer_{key}":np.repeat(scenes[key],branches,axis=0) for key in ("episode","start","goal")}
    paths = np.stack(replay)
    if args.paired:
        paths = np.stack((paths,np.stack(counterfactual)),axis=1).reshape(-1,20,2)
    data["buffer_commands"]=paths
    pool = pc.record(base,stats,data,"buffer",None,args.device,"tworoom")
    return pool,critical,simulated_steps


def buffers(base,preview,pool,critical,args,seed):
    rng=torch.Generator(device=args.device).manual_seed(seed+7821)
    order=torch.randperm(len(critical),device=args.device,generator=rng)
    labels=torch.as_tensor(critical,device=args.device)
    branches = 2 if args.paired else 1
    capacity = args.memory//branches
    count=capacity//2
    flagged=order[labels[order]][:count]
    if len(flagged)<count:
        raise RuntimeError(f"Only {int(labels.sum())} certified critical windows in the replay pool")
    with torch.no_grad():
        increase=pc.DynamicsLoss(preview)(*pool)-pc.DynamicsLoss(base)(*pool)
        scores=increase.reshape(-1,branches).mean(-1)
    hard=scores.topk(count).indices

    def fill(selected):
        return torch.cat((selected,order[~torch.isin(order,selected)][:capacity-len(selected)]))

    rows={"uniform":order[:capacity],"interference":fill(hard),"certified":fill(flagged)}
    groups = {key:(ids[:,None]*branches + torch.arange(branches,device=args.device)).flatten()
              for key,ids in rows.items()}
    return {key:tuple(x[ids] for x in pool) for key,ids in groups.items()}, {
        name:{"critical_states":int(labels[ids].sum()),"overlap_with_uniform":int(torch.isin(ids,rows["uniform"]).sum())}
        for name,ids in rows.items()}


def trial(base,args,seed):
    gain=transform(35)
    physics=lambda env:set_speed(env,.85)
    scene,witness=held_cases(seed,args.trials,(38.,77.),True,budget=args.budget,gains=(None,gain),
                             physics_by_gain=(None,physics),generation_start=180000+5000*SEEDS.index(seed))
    data=training_set(seed)
    commands=torch.as_tensor(data["train_commands"],device=args.device)
    stats=commands.mean((0,1)),commands.std((0,1))
    identity=torch.eye(2,device=args.device)
    fresh=pc.record(base,stats,data,"train",gain,args.device,"tworoom",physics=physics)
    old=pc.record(base,stats,data,"old_test",None,args.device,"tworoom")
    held_new=pc.record(base,stats,data,"old_test",gain,args.device,"tworoom",physics=physics)
    fit_seed=seed+3189
    started=time.perf_counter()
    ft=copy.deepcopy(base)
    pc.train(ft,fresh,None,"ft",args,fit_seed)
    training={"ft":time.perf_counter()-started}
    preview=ActionAdapter(ft,identity,stats)
    started=time.perf_counter()
    pool,labels,steps=memory_candidates(base,preview,stats,args,seed)
    choices,counts=buffers(base,ft,pool,labels,args,seed)
    archive_seconds=time.perf_counter()-started
    fits={"frozen":ActionAdapter(base,identity,stats),"ft":preview}
    for name,buffer in choices.items():
        started=time.perf_counter()
        model=copy.deepcopy(base)
        pc.train(model,fresh,buffer,"mir",args,fit_seed)
        training[name]=time.perf_counter()-started
        fits[name]=ActionAdapter(model,identity,stats)
    started=time.perf_counter()
    adapted=fit(base,fresh,stats,fit_seed,180)
    training["adapter"]=time.perf_counter()-started
    models=[fits["frozen"],adapted]
    old_states,actions=old
    threshold=cutoff(evidence(models,old_states[:,0],old_states[:,1],actions[:,0]))
    outputs={name:{"old_mse":pc.loss_on(model,old),"new_mse":pc.loss_on(model,held_new)}
             for name,model in fits.items()}
    for name,model in fits.items():
        for domain,physical,callback in (("old",None,None),("new",gain,physics)):
            outputs[name][domain]=check_evaluation(evaluate(base,[model],scene,args,seed+19,args.budget,
                                                             gain=physical,physics=callback,directed=True))
    outputs["adapter"]={}
    for domain,physical,callback in (("old",None,None),("new",gain,physics)):
        shared=prepare_starts(base,models,scene,args,seed+19,physical,"planned",0,physics=callback)
        _,_,before,after,_,command,_=shared
        route=choose(evidence(models,before,after,command),threshold)
        outputs["adapter"][domain]=check_evaluation(evaluate(base,models,scene,args,seed+19,5,shared,
                                                             gain=physical,physics=callback,route=route,directed=True))
    memory_bytes=sum(x.numel()*x.element_size() for x in choices["uniform"])
    return {"methods":outputs,"witness_lengths":witness,"train_seconds":training,"critical_pool":sum(labels),
            "pool_count":len(labels),"critical_counts":counts,"buffer_bytes":memory_bytes,
            "archive_seconds":archive_seconds,"annotated_steps":steps,
            "episodes":scene["episode"].tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--name",default="S26-tworoom-visual-replay")
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--samples",type=int,default=128)
    parser.add_argument("--rounds",type=int,default=12)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--budget",type=int,default=30)
    parser.add_argument("--updates",type=int,default=90)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--memory",type=int,default=16)
    parser.add_argument("--lr",type=float,default=.00035)
    parser.add_argument("--paired",action="store_true")
    args=parser.parse_args()
    args.task="tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("visual_recovery_memory.py","recovery_preserving_update.py","tworoom_certificate.py","tworoom_recovery.py",
           "tworoom_recovery_suite.py","visual_two_probe.py","visual_actuator_context.py","visual_recovery_pipeline.py",
           "unseen_actuator.py","pusht_continual.py","pusht_data_bridge.py","pusht_witness.py","standard_visual.py",
           "protection.py","propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    plan="visual_recovery_paired" if args.paired else "visual_recovery_memory"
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
            if args.device=="cuda":
                torch.cuda.reset_peak_memory_stats()
            result=trial(base,args,seed)
            elapsed=time.perf_counter()-started
            peak=torch.cuda.max_memory_allocated() if args.device=="cuda" else None
            write_json(part/"metrics.json",{**result,"seconds":elapsed,"peak_cuda_bytes":peak})
            meta["status"]="ok"
            print(seed,result["critical_counts"],
                  {k:[sum(v[d]["success"]) for d in ("old","new")] for k,v in result["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
