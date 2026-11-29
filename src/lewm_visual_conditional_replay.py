"""Use native feedback witnesses to test conditional visual replay."""

import argparse
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

import pusht_continual as replay
import pusht_data_bridge as bridge
import standard_visual as sv
from run import write_json
from tworoom_recovery_suite import transform


PROFILES = {"nominal": (0., 1., 0), "rotation_35": (35., 1., 0),
            "gain_075": (0., .75, 0), "delay_2": (0., 1., 2)}
SOURCES = ("lewm_visual_conditional_replay.py", "pusht_continual.py", "pusht_data_bridge.py",
           "standard_visual.py", "tworoom_recovery_suite.py", "run.py")


class Plant:
    def __init__(self, task, data, index, profile, training=False):
        self.env = sv.make_env(task)
        angle,gain,delay = PROFILES[profile]
        self.matrix = transform(angle)*gain
        self.queue = deque(np.zeros((delay,2),np.float32))
        self.elapsed = 0
        self.hit = 0
        bridge.initialize(self.env,data,index,task,training=training)

    def execute(self, commands, stop=True):
        for command in commands:
            if stop and self.hit:
                break
            self.queue.append(np.asarray(command,dtype=np.float32))
            applied = bridge.apply_gain(self.queue.popleft(),self.matrix)
            _,_,done,_,_ = self.env.step(applied)
            self.elapsed += 1
            if done and not self.hit:
                self.hit = self.elapsed


def batch_encode(base, frames, device):
    return torch.cat([sv.encode(base,frames[i:i+16],device) for i in range(0,len(frames),16)])


def collect(base,data,args,profile,stats,*,make_plant=Plant):
    frames = []
    for i,path in enumerate(data["commands"]):
        plant = make_plant(args.task,data,i,profile,training=True)
        try:
            frames.append(sv.shown_frame(plant.env))
            for offset in range(0,20,sv.BLOCK):
                plant.execute(path[offset:offset+sv.BLOCK],stop=False)
                frames.append(sv.shown_frame(plant.env))
        finally:
            plant.env.close()
    latent = batch_encode(base,frames,args.device).reshape(len(data["episode"]),5,-1)
    controls = torch.as_tensor(data["commands"][:,:20],device=args.device,dtype=torch.float32)
    return latent,((controls-stats[0])/stats[1]).reshape(len(latent),4,-1)


def planner(model,start,goal,args,seed,stats,horizon):
    rng = torch.Generator(device=args.device).manual_seed(seed)
    plan = bridge.cem(model,start,goal,args.samples,args.rounds,rng,horizon=horizon)
    return sv.decode_actions(plan,*stats).flatten(1,2).cpu().numpy()


def evaluate(base,model,data,args,profile,stats,seed):
    goals = batch_encode(base,data["frames"],args.device)
    hits = []
    for start in range(0,len(goals),args.parallel):
        indices = range(start,min(start+args.parallel,len(goals)))
        plants = [Plant(args.task,data,i,profile) for i in indices]
        try:
            stride = args.execute_blocks*sv.BLOCK
            for offset in range(0,50,stride):
                if all(p.hit for p in plants):
                    break
                observed = batch_encode(base,[sv.shown_frame(p.env) for p in plants],args.device)
                commands = planner(model,observed,goals[indices.start:indices.stop],args,seed*7919+start*101+offset,
                                   stats,min(5,(50-offset)//sv.BLOCK))
                for p,path in zip(plants,commands,strict=True):
                    p.execute(path[:stride])
            hits.extend(p.hit for p in plants)
        finally:
            for p in plants:
                p.env.close()
    return hits


def branch_bank(base,train,args,stats,seed,commit_blocks=1,challenger=None,profile="nominal"):
    rng = np.random.default_rng(seed+30477)
    case = sorted(rng.choice(len(train["episode"]),args.anchors,replace=False))
    goal = batch_encode(base,[train["frames"][i] for i in case],args.device)
    bank, states, times = [], [], []
    simulation_steps = 0
    for j,index in enumerate(case):
        plants = [Plant(args.task,train,index,profile) for _ in range(args.candidates)]
        try:
            start = batch_encode(base,[sv.shown_frame(plants[0].env)],args.device)
            generator_seed = seed*7975+j*37
            generator = torch.Generator(device=args.device).manual_seed(generator_seed)
            plans = bridge.cem(base,start,goal[j:j+1],args.samples,args.rounds,generator,return_elites=True)[0]
            demo = torch.as_tensor(train["commands"][index],device=args.device,dtype=start.dtype)
            demo = ((demo-stats[0])/stats[1]).reshape(1,5,sv.BLOCK,2)
            # Span the elite bank while retaining the author action continuation.
            if challenger is None:
                elite_spacing = torch.linspace(0,len(plans)-1,args.candidates-1,device=args.device).round().long()
                candidates = torch.cat((plans[elite_spacing],demo))
            else:
                generator.manual_seed(generator_seed)
                other = bridge.cem(challenger,start,goal[j:j+1],args.samples,args.rounds,generator,return_elites=True)[0]
                count = args.candidates-3
                selection = torch.linspace(1,len(plans)-1,(count+1)//2,device=args.device).round().long()
                alternate = torch.stack((plans[selection],other[selection]),dim=1).flatten(0,1)[:count]
                candidates = torch.cat((plans[:1],other[:1],alternate,demo))
            issued = sv.decode_actions(candidates,*stats).flatten(1,2).cpu().numpy()
            stride = commit_blocks*sv.BLOCK
            for p,command in zip(plants,issued,strict=True):
                p.execute(command[:stride])
            for t in range(stride,50,stride):
                live = [p for p in plants if not p.hit]
                if not live:
                    break
                observations = batch_encode(base,[sv.shown_frame(p.env) for p in live],args.device)
                targets = goal[j:j+1].expand(len(live),-1)
                paths = planner(base,observations,targets,args,seed*20711+j*101+t,stats,min(5,(50-t)//sv.BLOCK))
                for p,path in zip(live,paths,strict=True):
                    p.execute(path[:stride])
            bank.append(candidates.flatten(-2))
            states.append(start[0])
            times.append([p.hit for p in plants])
            simulation_steps += sum(p.elapsed for p in plants)
        finally:
            for p in plants:
                p.env.close()
    return (torch.stack(states),goal,torch.stack(bank),torch.as_tensor(times,device=args.device),
            np.asarray(case),simulation_steps)


def scores(model,state,goal,commands):
    future = sv.rollout(model,state,commands)[:,:,-1]
    return -(future-goal[:,None]).square().mean(-1)


class WitnessDistillation:
    def __init__(self,base,bank,args,seed,conditional):
        self.state,self.goal,self.command,times,_,_ = bank
        self.generator = torch.Generator(device=args.device).manual_seed(seed+14291)
        self.args = args
        with torch.no_grad():
            base_scores = scores(base,self.state,self.goal,self.command)
            self.scale = base_scores.std(-1,keepdim=True).clamp_min(.02)
            witnessed = times.gt(0)
            terminal = base_scores/self.scale+2.*witnessed
            teacher = terminal
            if conditional:
                active = witnessed.any(1,keepdim=True)
                success = terminal.masked_fill(active & ~witnessed,-torch.inf)
                earlier = success-4.*times/50.
                shift = success.logsumexp(1,keepdim=True)-earlier.logsumexp(1,keepdim=True)
                teacher = torch.where(witnessed,earlier+shift,terminal)
                torch.testing.assert_close((teacher.softmax(-1)*witnessed).sum(-1),
                                           (terminal.softmax(-1)*witnessed).sum(-1),rtol=1e-5,atol=1e-6)
            self.target = teacher.softmax(-1)

    def __call__(self,model):
        ids = torch.randint(len(self.state),(self.args.branch_batch,),device=self.args.device,generator=self.generator)
        logits = scores(model,self.state[ids],self.goal[ids],self.command[ids])/self.scale[ids]
        return self.args.weight*nn.functional.kl_div(logits.log_softmax(-1),self.target[ids],reduction="batchmean")


@torch.no_grad()
def affected_branches(base,preview,bank,use_planner_means=False):
    outcomes = bank[3]
    if use_planner_means:
        old,new = outcomes[:,0],outcomes[:,1]
    else:
        original = scores(base,*bank[:3]).argmax(-1,keepdim=True)
        updated = scores(preview,*bank[:3]).argmax(-1,keepdim=True)
        old = outcomes.gather(1,original).squeeze(1)
        new = outcomes.gather(1,updated).squeeze(1)
    return (old>0) & ((new==0)|((new-old)>=5))


def choice_audit(base,train,validation,args,seed):
    stats = tuple(torch.as_tensor(train[k],device=args.device,dtype=torch.float32) for k in ("norm_mean","norm_std"))
    old = collect(base,train,args,"nominal",stats)
    fresh = collect(base,train,args,args.profile,stats)
    preview = deepcopy(base)
    warm = argparse.Namespace(**{**vars(args),"updates":args.warmup})
    options = argparse.Namespace(**{**vars(args),"anchors":len(validation["episode"])})
    replay.train(preview,fresh,old,"mir",warm,seed+37492)
    groups = {}
    for profile in ("nominal",args.profile):
        bank = branch_bank(base,validation,options,stats,seed,commit_blocks=5,challenger=preview,profile=profile)
        values = bank[3].cpu().numpy()
        planner = values[:,:-1]
        best = np.where(planner>0,planner,51).min(-1)
        a,b = planner[:,0],planner[:,1]
        early = (b>0)&(best < b)
        groups[profile] = {"frozen_success":int((a>0).sum()),"preview_success":int((b>0).sum()),
                           "lost":int(((a>0)&(b==0)).sum()),"gained":int(((a==0)&(b>0)).sum()),
                           "bank_success":int((best<=50).sum()),"bank_rescues":int(((b==0)&(best<=50)).sum()),
                           "earlier_successes_available":int(early.sum()),"sum_earlier_steps":int((b-best)[early].sum()),
                           "hits":values.tolist(),"episodes":validation["episode"][bank[4]].tolist(),
                           "physical_steps":bank[5]}
    return {"groups":groups}


def run_trial(base,train,validation,args,seed):
    if args.choice_audit:
        return choice_audit(base,train,validation,args,seed)
    stats = tuple(torch.as_tensor(train[k],device=args.device,dtype=torch.float32) for k in ("norm_mean","norm_std"))
    old = collect(base,train,args,"nominal",stats)
    fresh = collect(base,train,args,args.profile,stats)
    new_validation = collect(base,validation,args,args.profile,stats)
    decisions = {}
    outcomes = {}
    methods = ("frozen","ft","er","mir","terminal","conditional")
    warmup_seconds = 0.
    teacher_start = base
    update_args = args
    if args.late_correction:
        methods = ("frozen","mir","terminal","conditional")
        if args.external_cases is not None:
            methods += ("er","full_mir")
        teacher_start = deepcopy(base)
        warm = argparse.Namespace(**{**vars(args),"updates":args.warmup})
        update_args = argparse.Namespace(**{**vars(args),"updates":args.updates-args.warmup})
        start = time.perf_counter()
        replay.train(teacher_start,fresh,old,"mir",warm,seed+37492)
        warmup_seconds = time.perf_counter()-start
        old_validation = collect(base,validation,args,"nominal",stats)
    started = time.perf_counter()
    challenger = teacher_start if args.paired_proposals else None
    bank = branch_bank(base,train,args,stats,seed,commit_blocks=args.execute_blocks if args.late_correction else 1,
                       challenger=challenger)
    labeling_seconds = time.perf_counter()-started
    times = bank[3].cpu().numpy()
    different_time = [len(set(row[row>0]))>1 for row in times]
    active = torch.ones(len(times),dtype=torch.bool,device=args.device)
    if args.late_correction:
        active = affected_branches(base,teacher_start,bank,use_planner_means=args.paired_proposals)
        if args.paired_proposals:
            update_args.weight = args.weight*float(active.float().mean())
        with torch.no_grad():
            decisions["warmup"] = scores(teacher_start,*bank[:3]).argmax(-1).cpu().tolist()
    selected_bank = (*[values[active] for values in bank[:4]],bank[4][active.cpu().numpy()],bank[5])
    for method in methods:
        uninterrupted = args.late_correction and method in ("er","full_mir")
        model = base if method=="frozen" else deepcopy(base if uninterrupted else teacher_start)
        correction = (WitnessDistillation(base,selected_bank,update_args,seed,method=="conditional")
                      if method in ("terminal","conditional") and bool(active.any()) else None)
        started = time.perf_counter()
        if method!="frozen":
            baseline = "mir" if method in ("terminal","conditional","full_mir") else method
            replay.train(model,fresh,old,baseline,args if uninterrupted else update_args,seed+1253,additional_loss=correction)
        training_seconds = time.perf_counter()-started
        with torch.no_grad():
            decisions[method] = scores(model,*bank[:3]).argmax(-1).cpu().tolist()
        result = {"training_seconds":training_seconds,"new_mse":replay.loss_on(model,new_validation)}
        if args.export_models is None:
            result["old_hit"] = evaluate(base,model,validation,args,"nominal",stats,seed)
            result["new_hit"] = evaluate(base,model,validation,args,args.profile,stats,seed)
        elif method!="frozen":
            target = args.export_models/str(seed)/method/"weights.pt"
            target.parent.mkdir(parents=True,exist_ok=True)
            torch.save(model.state_dict(),target)
            (target.parent/"config.json").write_bytes((args.bundle/args.task/"config.json").read_bytes())
            with target.open("rb") as checkpoint:
                result["weights_sha256"] = hashlib.file_digest(checkpoint,"sha256").hexdigest()
        outcomes[method] = result
        if args.late_correction:
            outcomes[method]["old_mse"] = replay.loss_on(model,old_validation)
    return {"methods":outcomes,"episodes":validation["episode"].tolist(),"stratum":validation["stratum"].tolist(),
            "recorded_witness_steps":validation["witness_steps"].tolist(),"profiles":validation["profiles"].tolist(),
            "branches":{"training_rows":bank[4].tolist(),"hit":times.tolist(),"multiple_witness_times":sum(different_time),
                        "env_steps":bank[5],"labeling_seconds":labeling_seconds,"selected_candidate":decisions,
                        "correction_rows":active.cpu().tolist(),"effective_weight":update_args.weight},
            "shared_warmup_seconds":warmup_seconds}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--task",choices=("pusht","reacher"),required=True)
    p.add_argument("--profile",choices=tuple(k for k in PROFILES if k!="nominal"),required=True)
    p.add_argument("--data",type=Path,default=Path("bench/v1"))
    p.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    p.add_argument("--external-cases",type=Path,help="Evaluate on the frozen author-sampled holdout")
    p.add_argument("--export-models",type=Path,help="Export fitted weights for published-planner evaluation")
    p.add_argument("--published-action-stats",type=Path,help="Use the original checkpoint's action scaler throughout")
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--seeds",nargs="+",type=int,default=(4201,4211))
    p.add_argument("--samples",type=int,default=160)
    p.add_argument("--rounds",type=int,default=16)
    p.add_argument("--parallel",type=int,default=8)
    p.add_argument("--execute-blocks",type=int,choices=(1,5),default=5)
    p.add_argument("--anchors",type=int,default=24)
    p.add_argument("--candidates",type=int,default=6)
    p.add_argument("--updates",type=int,default=64)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--branch-batch",type=int,default=5)
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--weight",type=float,default=.2)
    p.add_argument("--late-correction",action="store_true",help="Match the deployed commitment and correct regressions after a shared MIR warm-up")
    p.add_argument("--paired-proposals",action="store_true",help="Include mean plans from both frozen and adapted planners")
    p.add_argument("--choice-audit",action="store_true",help="Measure physical headroom of actual planner proposals on validation")
    p.add_argument("--warmup",type=int,default=48)
    args = p.parse_args()
    if args.late_correction and not 0<args.warmup<args.updates:
        p.error("The warm-up must leave some late correction updates")
    if args.paired_proposals and (not args.late_correction or args.candidates<3):
        p.error("Paired proposals require late correction and at least three candidates")
    if args.choice_audit and (args.external_cases is not None or args.candidates<3):
        p.error("The choice audit uses frozen validation and at least three candidates")
    if args.export_models is not None and (args.external_cases is None or not args.late_correction):
        p.error("Published-planner exports require the registered author-holdout update")
    if args.published_action_stats is not None and (args.external_cases is not None or not args.paired_proposals):
        p.error("Matched action scaling is a validation comparison of paired proposals")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest = (args.data/"MANIFEST.json").read_bytes()
    spec = json.loads(manifest)["tasks"][args.task]
    splits = {}
    roles = ("train",) if args.external_cases is not None else ("train","validation")
    for role in roles:
        entry = spec["splits"][role]
        path = args.data/entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry["sha256"]:
            raise ValueError(f"Frozen {role} data hash mismatch")
        splits[role] = bridge.load_windows(path)
    calibration_sha256 = None
    if args.published_action_stats is not None:
        calibration_sha256 = hashlib.sha256(args.published_action_stats.read_bytes()).hexdigest()
        with np.load(args.published_action_stats,allow_pickle=False) as calibration:
            for key in ("norm_mean","norm_std"):
                splits["train"][key] = calibration[key]
    external = None
    if args.external_cases is not None:
        path = args.external_cases/f"{args.task}.npz"
        external = json.loads((args.external_cases/f"{args.task}.json").read_bytes())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=external["dataset_sha256"]:
            raise ValueError("Frozen author holdout hash mismatch")
        splits["validation"] = bridge.load_windows(path)
        overlap = np.intersect1d(splits["train"]["episode"],splits["validation"]["episode"])
        if len(overlap) or "witness_steps" not in splits["validation"]:
            raise ValueError("Holdout comprises overlapping or not qualified authors' episodes")
    root = Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    sources = {}
    for name in SOURCES:
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    plan = "lewm_visual_late_correction" if args.late_correction else "lewm_visual_conditional_replay"
    if args.paired_proposals:
        plan = "lewm_visual_paired_proposals"
    if args.published_action_stats is not None:
        plan = "lewm_official_stats_update"
    if args.choice_audit:
        plan = "lewm_visual_choice_audit"
    if args.export_models is not None:
        (root/"plan.md").write_bytes(Path("configs/lewm_official_continual_check.md").read_bytes())
        (root/"method.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    elif external is None:
        (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    else:
        (root/"plan.md").write_bytes(Path("configs/lewm_author_holdout.md").read_bytes())
        (root/"method.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    base = sv.load_model(args.bundle,args.task,args.device)
    for seed in args.seeds:
        output = root/str(seed)
        output.mkdir()
        config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        write_json(output/"config.json",{**config,"seed":seed,"manifest_sha256":hashlib.sha256(manifest).hexdigest(),
                                         "author_holdout":external,"action_scaler_sha256":calibration_sha256})
        meta = {"sources":sources,"started":datetime.now(timezone.utc).isoformat(),"status":"running","command":sys.argv}
        write_json(output/"metadata.json",meta)
        start = time.perf_counter()
        try:
            result = run_trial(base,splits["train"],splits["validation"],args,seed)
            write_json(output/"metrics.json",{**result,"seconds":time.perf_counter()-start})
            meta["status"] = "ok"
            if args.choice_audit:
                print(args.task,args.profile,seed,{p:{k:v[k] for k in ("frozen_success","preview_success","bank_success")}
                                                   for p,v in result["groups"].items()},flush=True)
            elif args.export_models is None:
                print(args.task,args.profile,seed,{k:(np.count_nonzero(v["old_hit"]),np.count_nonzero(v["new_hit"]))
                                                   for k,v in result["methods"].items()},flush=True)
            else:
                print(args.task,args.profile,seed,list(result["methods"]),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(output/"metadata.json",meta)


if __name__ == "__main__":
    main()
