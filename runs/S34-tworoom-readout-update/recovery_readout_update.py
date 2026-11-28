"""Backpropagate verified recovery labels through an adapting visual transition model."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import torch
from torch import nn

import pusht_continual as pc
from recovery_preserving_update import check_evaluation
from run import write_json
import standard_visual as sv
from tworoom_certificate import evaluate
from tworoom_recovery import SEEDS, held_cases, training_set
from tworoom_recovery_suite import set_speed, transform
from visual_actuator_context import ActionAdapter
from visual_recovery_readout import BUDGETS, annotate, fit


def auxiliary_loss(readout,transitions,labels,stats,args,seed,method):
    network,origin,scale=readout
    network.requires_grad_(False)
    available=torch.nonzero(labels>=0,as_tuple=False).flatten()
    rng=torch.Generator(device=args.device).manual_seed(seed+3152)
    identity=torch.eye(2,device=args.device)
    raw=transitions["commands"].view(-1,sv.BLOCK,2)
    controls=((raw-stats[0])/stats[1]).flatten(1)

    def loss(model):
        row=available[torch.randint(len(available),(args.auxiliary_batch,),device=args.device,generator=rng)]
        i=row//len(BUDGETS)
        adapter=ActionAdapter(model,identity,stats)
        forecast=sv.rollout(adapter,transitions["before"][i],controls[i,None,None])[:,0,0]
        if method=="forecast":
            return args.forecast_weight*(forecast-transitions["after"][i]).square().mean()
        goal=transitions["goal"][i]
        deadline=transitions["requested"][row,None]
        observations=torch.cat((deadline,forecast,goal,forecast-goal),dim=1)
        logit=network((observations-origin)/scale)[:,0]
        return args.recovery_weight*nn.functional.binary_cross_entropy_with_logits(logit,labels[row].float())

    return loss


def trial(base,args,seed):
    order=SEEDS.index(seed)
    gain=transform(35)
    def drift(env):
        set_speed(env,.85)

    old_layouts,_=held_cases(seed,96,(38.,77.),True,generation_start=390000+5000*order,gains=(None,))
    test_layouts,paths=held_cases(seed,args.trials,(38.,77.),True,generation_start=420000+5000*order,
                                 gains=(None,gain),physics_by_gain=(None,drift),budget=args.budget)
    started=time.perf_counter()
    feature,label,_,transitions=annotate(base,old_layouts,((0,1.),),args,seed+5181,return_transitions=True)
    readout=fit(feature["image"],label,args,seed+5379,steps=args.readout_updates)
    readout_seconds=time.perf_counter()-started
    records=training_set(seed)
    commands=torch.as_tensor(records["train_commands"],device=args.device)
    stats=commands.mean((0,1)),commands.std((0,1))
    original=pc.record(base,stats,records,"train",None,args.device,"tworoom")
    fresh=pc.record(base,stats,records,"train",gain,args.device,"tworoom",physics=drift)
    held_old=pc.record(base,stats,records,"old_test",None,args.device,"tworoom")
    held_new=pc.record(base,stats,records,"old_test",gain,args.device,"tworoom",physics=drift)
    variants={"frozen":base}
    timings={}
    for name in ("ft","mir","mir_forecast","mir_recovery_readout"):
        before=time.perf_counter()
        model=copy.deepcopy(base)
        objective=None
        if name=="mir_forecast":
            objective=auxiliary_loss(readout,transitions,label,stats,args,seed,"forecast")
        elif name=="mir_recovery_readout":
            objective=auxiliary_loss(readout,transitions,label,stats,args,seed,"recovery")
        pc.train(model,fresh,original,"ft" if name=="ft" else "mir",args,seed+3189,additional_loss=objective)
        timings[name]=time.perf_counter()-before
        variants[name]=model
    identity=torch.eye(2,device=args.device)
    results={}
    for name,model in variants.items():
        wrapped=ActionAdapter(model,identity,stats)
        values={"old_mse":pc.loss_on(model,held_old),"new_mse":pc.loss_on(model,held_new)}
        for domain,physical,configure in (("old",None,None),("new",gain,drift)):
            values[domain]=check_evaluation(evaluate(base,[wrapped],test_layouts,args,seed+19,args.budget,
                                                     gain=physical,physics=configure,directed=True))
        results[name]=values
    return {"methods":results,"timings":timings,"readout_seconds":readout_seconds,"auxiliary_known":int((label>=0).sum()),
            "auxiliary_negative":int((label==0).sum()),"witness_lengths":paths,"episodes":test_layouts["episode"].tolist(),
            "auxiliary_data_bytes":sum(x.numel()*x.element_size() for x in (*transitions.values(),label))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S34-tworoom-readout-update")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS[:2])
    parser.add_argument("--trials",type=int,default=14)
    parser.add_argument("--budget",type=int,default=30)
    parser.add_argument("--samples",type=int,default=128)
    parser.add_argument("--rounds",type=int,default=12)
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--updates",type=int,default=90)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--lr",type=float,default=.00035)
    parser.add_argument("--auxiliary-batch",type=int,default=16)
    parser.add_argument("--forecast-weight",type=float,default=.25)
    parser.add_argument("--recovery-weight",type=float,default=.05)
    parser.add_argument("--readout-updates",type=int,default=420)
    args=parser.parse_args()
    args.task="tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("recovery_readout_update.py","visual_recovery_readout.py","recovery_preserving_update.py","tworoom_certificate.py",
           "tworoom_recovery.py","tworoom_recovery_suite.py","visual_two_probe.py","visual_actuator_context.py",
           "visual_recovery_pipeline.py","unseen_actuator.py","pusht_continual.py","pusht_data_bridge.py","pusht_witness.py",
           "standard_visual.py","protection.py","propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/recovery_readout_update.md").read_bytes())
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
            print(seed,{m:[sum(r[d]["success"]) for d in ("old","new")] for m,r in result["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
