"""Compare direct world-model updates with and without feedback-inferred action frames."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import lewm_visited_timing as timing
import lewm_visual_conditional_replay as visual
import pusht_continual as replay
import pusht_data_bridge as bridge
import standard_visual as sv
from run import write_json


class FramedPredictor:
    def __init__(self, model, matrices, stats):
        self.model = model
        self.matrices = matrices
        self.center,self.scale = stats

    def action_encoder(self, actions):
        raw = actions.reshape(len(self.matrices),-1,actions.shape[1],sv.BLOCK,2)*self.scale+self.center
        effective = torch.einsum("bshad,bed->bshae",raw.clamp(-1,1),self.matrices).clamp(-1,1)
        normalized = ((effective-self.center)/self.scale).reshape_as(actions)
        return self.model.action_encoder(normalized)

    def predict(self, observations, actions):
        return self.model.predict(observations,actions)


def effective_commands(transitions, matrix, stats):
    latent,actions = transitions
    raw = actions.reshape(*actions.shape[:-1],sv.BLOCK,2)*stats[1]+stats[0]
    effective = (raw.clamp(-1,1)@matrix.T).clamp(-1,1)
    return latent,((effective-stats[0])/stats[1]).reshape_as(actions)


class ActionFrameEvidence:
    ANGLES = (0,-55,-35,-15,15,35,55)
    FACTORS = (1.,.75,1.25)
    GRID_SIZE = len(ANGLES)*len(FACTORS)

    def __init__(self, base, stats, device):
        self.library = torch.as_tensor(np.stack([visual.transform(a)*g for g in self.FACTORS for a in self.ANGLES]),
                                       dtype=torch.float32,device=device)
        self.prior = torch.full((len(self.library),),-.7,device=device)
        self.prior[0] = 0.
        self.base = base
        self.mean,self.scale = stats

    def initial(self, target):
        return target.new_zeros((len(target),len(self.library)))

    def forecasts(self, before, issued):
        action = torch.as_tensor(issued,device=before.device,dtype=before.dtype)
        effective = torch.einsum("bad,ked->bkae",action,self.library).clamp(-1,1)
        normalized = ((effective-self.mean)/self.scale).flatten(-2)[:,:,None]
        return sv.rollout(self.base,before,normalized)[:,:,0]

    @staticmethod
    def accumulate(old, residual):
        error = residual.square().mean(-1)
        minimum = error.min(-1,keepdim=True).values
        scale = minimum.clamp_min(1e-7)
        return .9*old-2*(error-minimum)/scale, scale

    @torch.no_grad()
    def update(self, old, before, after, issued):
        score, _ = self.accumulate(old, self.forecasts(before, issued)-after[:,None])
        return score

    def choice(self, score):
        return (score+self.prior).argmax(-1)

    def matrices(self, score):
        return self.library[self.choice(score)]


@torch.no_grad()
def evaluate(base, model, validation, args, profile, stats, seed, evidence):
    goals = visual.batch_encode(base,validation["frames"],args.device)
    outcomes = []
    extra = 0
    search = 0
    selected = []
    compare_frames = getattr(args, "compare_frames", False)
    frame_error = []
    for start in range(0,len(goals),args.parallel):
        indices = range(start,min(start+args.parallel,len(goals)))
        plants = [visual.Plant(args.task,validation,index,profile) for index in indices]
        target = goals[indices.start:indices.stop]
        weights = None if evidence is None else evidence.initial(target)
        if compare_frames:
            truth = target.new_tensor(np.asarray([plant.matrix for plant in plants]))
        try:
            for tick in range(0,sv.BUDGET,sv.BLOCK):
                if all(plant.hit for plant in plants):
                    break
                observed = timing.encode(base,plants,args)
                planner = base if tick==0 else model
                if tick and evidence is not None:
                    weights = evidence.update(weights,before,observed,last)
                    matrices = evidence.matrices(weights)
                    planner = FramedPredictor(model,matrices,stats)
                    extra += len(plants)*len(evidence.library)
                    selected.extend(evidence.choice(weights).cpu().tolist())
                    if compare_frames:
                        active = [not plant.hit for plant in plants]
                        error = (matrices - truth).square().sum(dim=(-1, -2)).sqrt()
                        frame_error.extend(error[active].cpu().tolist())
                horizon = min(sv.HORIZON,(sv.BUDGET-tick)//sv.BLOCK)
                options = args
                if tick and evidence is None and args.match_context_cost:
                    draws = (ActionFrameEvidence.GRID_SIZE+args.rounds*horizon-1)//(args.rounds*horizon)
                    options = argparse.Namespace(**{**vars(args),"samples":args.samples+draws})
                plan = visual.planner(planner,observed,target,options,seed*7919+start*101+tick,stats,horizon)
                search += len(plants)*options.samples*options.rounds*horizon
                last = plan[:,:sv.BLOCK]
                timing.apply(plants,last)
                before = observed
            outcomes.extend(plant.hit for plant in plants)
        finally:
            for plant in plants:
                plant.env.close()
    result = {"hit":outcomes,"evidence_transitions":extra,"search_transitions":search,
              "mode_histogram":np.bincount(selected).tolist()}
    if compare_frames and evidence is not None:
        result["calibration_frobenius_errors"] = frame_error
    return result


def trial(base, old, new, validation, args, stats, seed):
    rotation = torch.as_tensor(visual.transform(35),dtype=old[0].dtype,device=args.device)
    common = effective_commands(new,rotation,stats)
    evidence = ActionFrameEvidence(base,stats,args.device)
    result = {}
    rows = {
        "mir":(new,args.lr,None,"mir"),"slow_mir":(new,args.lr/10,None,"mir"),
        "er":(new,args.lr,None,"er"),"slow_er":(new,args.lr/10,None,"er"),
        "frozen_context":(None,args.lr,evidence,"mir"),"adapted_context":(common,args.lr/10,evidence,"mir"),
    }
    for method in args.arms:
        fresh,rate,context,scheme = rows[method]
        model = base
        if fresh is not None:
            model = deepcopy(base)
            options = argparse.Namespace(**{**vars(args),"lr":rate})
            replay.train(model,fresh,old,scheme,options,seed+1253)
        result[method] = {d:evaluate(base,model,validation,args,p,stats,seed,context)
                          for d,p in (("old","nominal"),("new","rotation_35"))}
        print(args.task,seed,method,[np.count_nonzero(result[method][d]["hit"]) for d in ("old","new")],flush=True)
    return {"methods":result,"episodes":validation["episode"].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--task",choices=("pusht","reacher"),required=True)
    parser.add_argument("--seed",type=int,default=4703)
    parser.add_argument("--seeds",type=int,nargs="+")
    parser.add_argument("--data",type=Path,default=Path("bench/v1"))
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--published-action-stats",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--parallel",type=int,default=8)
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--rounds",type=int,default=10)
    parser.add_argument("--updates",type=int,default=96)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--lr",type=float,default=.0003)
    parser.add_argument("--arms",nargs="+",choices=("mir","slow_mir","er","slow_er","frozen_context","adapted_context"),
                        default=("mir","slow_mir","frozen_context","adapted_context"))
    parser.add_argument("--method-holdout",action="store_true")
    parser.add_argument("--match-context-cost",action="store_true")
    args = parser.parse_args()
    seeds = args.seeds or [args.seed]
    if len(set(seeds))!=len(seeds):
        parser.error("Training seeds must be distinct")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest = args.data/"MANIFEST.json"
    definitions = json.loads(manifest.read_bytes())["tasks"][args.task]["splits"]
    sets = {}
    for split in ("train","validation"):
        actual = "test" if split=="validation" and args.method_holdout else split
        path = args.data/definitions[actual]["file"]
        if timing.digest(path)!=definitions[actual]["sha256"]:
            raise ValueError(f"Frozen split hash mismatch for {split}")
        sets[split] = bridge.load_windows(path)
    if args.method_holdout:
        sets["validation"] = timing.test_subset(sets["validation"],mechanism=False)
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
        sources[name] = timing.digest(source)
    plan = "lewm_feedback_method_confirmation.md" if args.method_holdout else "lewm_feedback_conditioned_update.md"
    if args.seeds is not None and not args.method_holdout:
        plan = "lewm_feedback_development_repeat.md"
    (root/"plan.md").write_bytes((Path("configs")/plan).read_bytes())
    base = sv.load_model(args.bundle,args.task,args.device)
    old = visual.collect(base,sets["train"],args,"nominal",stats)
    new = visual.collect(base,sets["train"],args,"rotation_35",stats)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    for seed in seeds:
        output = root/str(seed)
        output.mkdir()
        write_json(output/"config.json",{**config,"seed":seed,"manifest_sha256":timing.digest(manifest),
                   "action_scaler_sha256":timing.digest(args.published_action_stats)})
        meta = {"sources":sources,"started":datetime.now(timezone.utc).isoformat(),"status":"running","command":sys.argv}
        write_json(output/"metadata.json",meta)
        start = time.perf_counter()
        try:
            result = trial(base,old,new,sets["validation"],args,stats,seed)
            write_json(output/"metrics.json",{**result,"seconds":time.perf_counter()-start})
            meta["status"] = "ok"
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(output/"metadata.json",meta)


if __name__ == "__main__":
    main()
