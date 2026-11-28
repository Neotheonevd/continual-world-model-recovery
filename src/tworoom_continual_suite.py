"""Measure model-update forgetting across the complete TwoRoom benchmark matrix."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import torch

import pusht_continual as pc
import pusht_data_bridge as bridge
from run import write_json
import standard_visual as sv
from tworoom_certificate import evaluate
from tworoom_recovery import ALL_SEEDS, SEEDS, held_cases, path_to_goal, training_set
from tworoom_recovery_suite import PROFILES, set_speed, transform
from visual_actuator_context import ActionAdapter


DEADLINES=(10,15,20,25,40)
TRAINING=((35,1.),(0,.85),(80,.75))
METHODS=("ft","er","mir","ewc")


def fisher_penalty(model, memory, weight):
    anchor = copy.deepcopy(model)
    anchor.action_encoder.requires_grad_(True)
    anchor.pred_proj.requires_grad_(True)
    params = {name:p for name,p in anchor.named_parameters() if p.requires_grad}
    diagonal = {name:torch.zeros_like(p) for name,p in params.items()}
    loss = pc.DynamicsLoss(anchor)
    for batch in zip(*memory,strict=True):
        value = loss(*(x.unsqueeze(0) for x in batch))[0]
        gradients = torch.autograd.grad(value,tuple(params.values()))
        for name, derivative in zip(params,gradients,strict=True):
            diagonal[name] += derivative.detach().square() / len(memory[0])
    origin = {name:p.detach() for name,p in params.items()}

    def penalty(adapted):
        current = dict(adapted.named_parameters())
        return weight*sum((diagonal[n]*(current[n]-origin[n]).square()).sum() for n in origin)

    return penalty


def train(base,args,seed):
    data=training_set(seed)
    raw=torch.as_tensor(data["train_commands"],device=args.device)
    stats=raw.mean((0,1)),raw.std((0,1))
    memory=pc.record(base,stats,data,"train",None,args.device,"tworoom")
    old=pc.record(base,stats,data,"old_test",None,args.device,"tworoom")
    models={name:copy.deepcopy(base) for name in METHODS}
    ewc=fisher_penalty(base,memory,args.ewc)
    history=[]
    for step,(rotation,speed) in enumerate(TRAINING):
        begin=time.perf_counter()
        gain=transform(rotation)
        def config(env):
            set_speed(env,speed)
        fresh=pc.record(base,stats,data,"train",gain,args.device,"tworoom",physics=config)
        test=pc.record(base,stats,data,"old_test",gain,args.device,"tworoom",physics=config)
        row={}
        for name,model in models.items():
            pc.train(model,fresh,memory,"ft" if name=="ewc" else name,args,seed*71+step,
                     additional_loss=ewc if name=="ewc" else None)
            row[name]={"old_mse":pc.loss_on(model,old),"new_mse":pc.loss_on(model,test)}
        history.append({"rotation":rotation,"speed":speed,"methods":row,"seconds":time.perf_counter()-begin})
    identity=torch.eye(2,device=args.device)
    return {n:ActionAdapter(m,identity,stats) for n,m in {"frozen":base,**models}.items()},history


def witness_lengths(scenes,gain,config):
    env=sv.make_env("tworoom")
    paths=[]
    try:
        for i in range(len(scenes["episode"])):
            bridge.initialize(env,scenes,i,"tworoom",physics=config)
            path=path_to_goal(env,gain)
            paths.append(None if path is None else len(path))
        return paths
    finally:
        env.close()


def summarize(outcome):
    if outcome["projection_errors"]:
        raise RuntimeError("A controller exceeded a premise of the continuous certificate")
    return {key:outcome[key] for key in ("success","success_steps","first_impossible","prediction_mse") if key in outcome}


def trial(base,args,seed,folder):
    started=time.perf_counter()
    scenes,_=held_cases(seed,args.trials,(38.,77.),True,generation_start=210000+5000*ALL_SEEDS.index(seed),gains=(None,))
    fits,history=train(base,args,seed)
    cells={}
    summary={"training":history,"cells":cells,
             "scenes":[{"episode":int(x),"start":s.tolist(),"goal":g.tolist()}
                       for x,s,g in zip(scenes["episode"],scenes["start"],scenes["goal"],strict=True)]}
    for rotation,speed in PROFILES:
        gain=transform(rotation)
        def config(env):
            set_speed(env,speed)
        name=f"rotation-{rotation}_speed-{speed:g}"
        witness=witness_lengths(scenes,gain,config)
        cells[name]={"witness_lengths":witness,"deadlines":{}}
        for deadline in DEADLINES:
            args.budget=deadline
            methods={}
            for key,model in fits.items():
                result=evaluate(base,[model],scenes,args,seed+107,deadline,gain=gain,physics=config,directed=True)
                methods[key]=summarize(result)
            cells[name]["deadlines"][str(deadline)]=methods
        summary["seconds"]=time.perf_counter()-started
        summary["peak_cuda_bytes"]=torch.cuda.max_memory_allocated() if args.device=="cuda" else None
        write_json(folder/"metrics.json",summary)
        print(seed,name,"complete",round(summary["seconds"],1),flush=True)
    del args.budget


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S28-tworoom-continual-suite")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,choices=ALL_SEEDS,default=SEEDS[:2])
    parser.add_argument("--trials",type=int,default=6)
    parser.add_argument("--updates",type=int,default=90)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--lr",type=float,default=.00035)
    parser.add_argument("--ewc",type=float,default=20.)
    parser.add_argument("--samples",type=int,default=80)
    parser.add_argument("--rounds",type=int,default=8)
    parser.add_argument("--parallel",type=int,default=6)
    parser.add_argument("--confirmation",action="store_true")
    args=parser.parse_args()
    args.task="tworoom"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=sv.load_model(args.bundle,args.task,args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    filenames=("tworoom_continual_suite.py","tworoom_certificate.py","tworoom_recovery.py","tworoom_recovery_suite.py",
               "visual_two_probe.py","visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py",
               "pusht_continual.py","pusht_data_bridge.py","pusht_witness.py","standard_visual.py","protection.py",
               "propagation.py","run.py")
    sources={}
    for name in filenames:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    plan="tworoom_continual_confirm" if args.confirmation else "tworoom_continual_suite"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed,
                                       "profiles":PROFILES,"deadlines":DEADLINES,"training":TRAINING})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"torch":torch.__version__,
              "hardware":torch.cuda.get_device_name() if args.device=="cuda" else "CPU"}
        write_json(part/"metadata.json",meta)
        try:
            if args.device=="cuda":
                torch.cuda.reset_peak_memory_stats()
            trial(model,args,seed,part)
            meta["status"]="ok"
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
