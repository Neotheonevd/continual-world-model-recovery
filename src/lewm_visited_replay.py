"""Compare timing-labelled replay with equal-state uniform and success-only replay."""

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
from torch.nn.functional import softplus

import lewm_visited_timing as timing
import lewm_visual_conditional_replay as visual
import pusht_continual as replay
import pusht_data_bridge as bridge
import standard_visual as sv
from run import write_json


class ReplayTransitionLoss:
    def __init__(self, pool, scheme, args, seed):
        state, command, target, success, wait_failed = map(torch.stack,zip(*pool,strict=True))
        self.data = state,command,target
        self.success = success.bool()
        self.intervention = success.bool()&wait_failed.bool()
        uniform = torch.ones_like(success,dtype=torch.float32)/len(success)
        flagged = {"uniform":torch.zeros_like(self.success),"success":self.success,
                   "intervention":self.intervention}[scheme]
        self.probabilities = .5*(uniform+flagged/flagged.sum()) if flagged.any() else uniform
        self.batch = args.batch
        self.weight = args.weight
        self.generator = torch.Generator(device=args.device).manual_seed(seed)
        self.sampled = torch.zeros(3,dtype=torch.int64,device=args.device)

    def __call__(self, model):
        index = torch.multinomial(self.probabilities,self.batch,replacement=True,generator=self.generator)
        state,command,target = (arr[index] for arr in self.data)
        prediction = sv.rollout(model,state,command[:,None,None])[:,0,0]
        self.sampled[0] += len(index)
        self.sampled[1] += self.success[index].sum()
        self.sampled[2] += self.intervention[index].sum()
        return self.weight*(prediction-target).square().mean()


class ContinuationPreference:
    def __init__(self, bank, repeats, args, seed):
        states, goals, plans, immediate, waiting = zip(*bank,strict=True)
        self.inputs = tuple(torch.stack(items) for items in (states,goals,plans))
        self.effects = torch.as_tensor(np.stack(immediate).astype(float)-np.stack(waiting),
                                       dtype=self.inputs[0].dtype,device=args.device)[:,:repeats].mean(-1)
        self.batch = args.batch
        self.weight = args.weight
        self.generator = torch.Generator(device=args.device).manual_seed(seed)

    def __call__(self, model):
        ids = torch.randint(len(self.effects),(self.batch,),device=self.effects.device,generator=self.generator)
        state,goal,controls = (x[ids] for x in self.inputs)
        forecast = sv.rollout(model,state,controls)[:,:,-1]
        log_cost = (forecast-goal[:,None]).square().mean(-1).clamp_min(1e-8).log()
        margin = log_cost[:,1]-log_cost[:,0]
        gain = self.effects[ids]
        return self.weight*(gain.abs()*softplus(-gain.sign()*margin)).mean()


def ranked_trial(base, preview, old, new, train, validation, args, stats, seed):
    bank = []
    label_args = argparse.Namespace(**{**vars(args),"samples":64,"rounds":8,"limit":None,
                                       "wait_blocks":1,"paired_repeats":4})
    start = time.perf_counter()
    labels = timing.collect(base,preview,train,label_args,"nominal",stats,seed,rank_bank=bank)
    elapsed = time.perf_counter()-start
    if not bank:
        raise RuntimeError("No eligible old states for ranking")
    effects = np.stack([r[3].astype(float)-r[4] for r in bank]).mean(-1)
    support = {"eligible_pairs":len(bank),"positive":int((effects>0).sum()),"negative":int((effects<0).sum())}
    continued = argparse.Namespace(**{**vars(args),"updates":32})
    evaluation = argparse.Namespace(**{**vars(args),"samples":96,"rounds":10,"execute_blocks":1})
    outcomes = {}
    for scheme,repeats in (("mir",0),("single_pair",1),("repeated_pair",4)):
        model = deepcopy(preview)
        loss = ContinuationPreference(bank,repeats,args,seed+621) if repeats else None
        replay.train(model,new,old,"mir",continued,seed+2831,additional_loss=loss)
        outcomes[scheme] = {d:visual.evaluate(base,model,validation,evaluation,p,stats,seed)
                            for d,p in (("old","nominal"),("new","rotation_35"))}
        print(args.task,seed,scheme,[np.count_nonzero(outcomes[scheme][d]) for d in ("old","new")],flush=True)
    return {"methods":outcomes,"support":support,"labels":labels,"label_seconds":elapsed,
            "episodes":validation["episode"].tolist()}


def trial(base, train, validation, args, stats, seed):
    old = visual.collect(base,train,args,"nominal",stats)
    new = visual.collect(base,train,args,"rotation_35",stats)
    preview = deepcopy(base)
    replay.train(preview,new,old,"mir",args,seed+1253)
    if args.rank_pairs:
        return ranked_trial(base,preview,old,new,train,validation,args,stats,seed)
    bank = []
    start = time.perf_counter()
    label_args = argparse.Namespace(**{**vars(args),"samples":64,"rounds":8,"limit":None,"wait_blocks":1})
    labels = timing.collect(base,preview,train,label_args,"nominal",stats,seed,replay_bank=bank)
    elapsed = time.perf_counter()-start
    count = {"total":len(bank),"success":sum(bool(row[3]) for row in bank),
             "intervention":sum(bool(row[3] and row[4]) for row in bank)}
    if not bank:
        raise RuntimeError("No complete old-task transitions were collected")
    # Keep weights and samples fixed across comparisons except for the replay allocation.
    pool = [(*row[:3],*[torch.tensor(bool(flag),device=args.device,dtype=torch.bool) for flag in row[3:]]) for row in bank]
    continued = argparse.Namespace(**{**vars(args),"updates":32})
    options = argparse.Namespace(**{**vars(args),"samples":96,"rounds":10,"execute_blocks":1})
    outcomes = {}
    for scheme in ("mir","uniform","success","intervention"):
        model = deepcopy(preview)
        loss = None if scheme=="mir" else ReplayTransitionLoss(pool,scheme,args,seed+621)
        replay.train(model,new,old,"mir",continued,seed+2831,additional_loss=loss)
        outcomes[scheme] = {d:visual.evaluate(base,model,validation,options,p,stats,seed)
                            for d,p in (("old","nominal"),("new","rotation_35"))}
        outcomes[scheme]["sampled"] = None if loss is None else loss.sampled.tolist()
    return {"methods":outcomes,"labels":labels,"label_seconds":elapsed,"support":count,
            "episodes":validation["episode"].tolist()}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--task",choices=("pusht","reacher"),required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=(4703,))
    parser.add_argument("--data",type=Path,default=Path("bench/v1"))
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--published-action-stats",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--parallel",type=int,default=6)
    parser.add_argument("--updates",type=int,default=64)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--weight",type=float,default=.1)
    parser.add_argument("--rank-pairs",action="store_true")
    parser.add_argument("--lr",type=float,default=.0003)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest = args.data/"MANIFEST.json"
    definitions = json.loads(manifest.read_bytes())["tasks"][args.task]["splits"]
    sets = {}
    for role in ("train","validation"):
        path = args.data/definitions[role]["file"]
        if digest(path)!=definitions[role]["sha256"]:
            raise ValueError(f"Frozen {role} hash mismatch")
        sets[role] = bridge.load_windows(path)
    with np.load(args.published_action_stats,allow_pickle=False) as calibration:
        stats = tuple(torch.as_tensor(calibration[k],device=args.device,dtype=torch.float32)
                      for k in ("norm_mean","norm_std"))
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in (Path(__file__).name,"lewm_visited_timing.py",*visual.SOURCES,
                 "tworoom_certificate.py","tworoom_recovery.py"):
        source = Path(__file__).with_name(name)
        (root/name).write_bytes(source.read_bytes())
        sources[name] = digest(source)
    plan = "lewm_fixed_candidate_preference.md" if args.rank_pairs else "lewm_visited_replay.md"
    (root/"plan.md").write_bytes((Path("configs")/plan).read_bytes())
    base = sv.load_model(args.bundle,args.task,args.device)
    for seed in args.seeds:
        output = root/str(seed)
        output.mkdir()
        config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        write_json(output/"config.json",{**config,"seed":seed,"manifest_sha256":digest(manifest),
                   "action_scaler_sha256":digest(args.published_action_stats)})
        meta = {"sources":sources,"started":datetime.now(timezone.utc).isoformat(),"status":"running",
                "command":sys.argv}
        write_json(output/"metadata.json",meta)
        start = time.perf_counter()
        try:
            data = trial(base,sets["train"],sets["validation"],args,stats,seed)
            write_json(output/"metrics.json",{**data,"seconds":time.perf_counter()-start})
            print(args.task,seed,data["support"],{m:tuple(np.count_nonzero(r[d]) for d in ("old","new"))
                                                 for m,r in data["methods"].items()},flush=True)
            meta["status"] = "ok"
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(output/"metadata.json",meta)


if __name__ == "__main__":
    main()
