"""Learn a conservative recovery readout from image transitions with physical audit labels."""

import argparse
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
from tworoom_certificate import PlantBound, position
from tworoom_recovery import SEEDS, held_cases, path_to_goal
from tworoom_recovery_suite import label, set_speed, transform


BUDGETS=(10,13,16,20,30)
TRAIN_PROFILES=((0,1.),(35,.85),(60,1.))
NOVEL_PROFILES=((20,.74),(80,1.25),(50,1.1))


def annotate(base,scenes,profiles,args,seed,*, return_transitions=False):
    device=args.device
    rng=np.random.default_rng(seed)
    env=sv.make_env("tworoom")
    images,ids,valid,actions=[],[],[],[]
    try:
        for rotation,speed in profiles:
            gain=transform(rotation)
            for i,identifier in enumerate(scenes["episode"]):
                bridge.initialize(env,scenes,i,"tworoom",physics=lambda e:set_speed(e,speed))
                start=position(env)
                goal=scenes["goal"][i]
                direction=start-goal
                direction=direction/max(1.,float(np.max(np.abs(direction))))
                probe=rng.uniform(-1.,1.,(sv.BLOCK,2))
                if rng.random()<.5:
                    probe=(probe*.25+direction*.7).clip(-1,1)
                before=sv.shown_frame(env).copy()
                if bridge.step(env,probe,gain):
                    continue
                where=position(env)
                bound=PlantBound.from_env(env)
                frame=sv.shown_frame(env).copy()
                lower=bound.directed_distance(where,goal)
                continuation=path_to_goal(env,gain)
                success_steps=None if continuation is None else len(continuation)
                classes=[label(b-sv.BLOCK,lower,success_steps) for b in BUDGETS]
                images.extend((before,frame,scenes["frames"][i]))
                ids.append(int(identifier))
                valid.append([{"impossible":0,"witnessed":1,"unknown":-1}[c] for c in classes])
                actions.append(probe.flatten())
    finally:
        env.close()
    encoded=torch.cat([sv.encode(base,images[i:i+60],device) for i in range(0,len(images),60)])
    previous,current,goal=encoded.reshape(-1,3,encoded.shape[-1]).unbind(1)
    requested=current.new_tensor(BUDGETS).repeat(len(current),1).flatten()/30
    chosen=torch.as_tensor(np.stack(actions),dtype=current.dtype,device=device)
    diff=(current-goal).square().mean(-1,keepdim=True)
    n=len(BUDGETS)
    time_and_distance=torch.column_stack((requested,diff.repeat_interleave(n,dim=0)))
    observation=torch.cat((requested[:,None],torch.cat((current,goal,current-goal),dim=1).repeat_interleave(n,dim=0)),dim=1)
    history=torch.cat((observation,torch.cat((current-previous,chosen),dim=1).repeat_interleave(n,dim=0)),dim=1)
    labels=torch.as_tensor(valid,dtype=torch.long,device=device).flatten()
    scene=np.repeat(np.asarray(ids),n)
    features={"distance":time_and_distance,"image":observation,"history":history}
    if return_transitions:
        transitions = {"before":previous,"after":current,"goal":goal,"commands":chosen,"requested":requested}
        return features,labels,scene,transitions
    return features,labels,scene


def fit(x,y,args,seed,*, steps=None):
    known=y>=0
    x,y=x[known],y[known]
    position=x.mean(0)
    scale=x.std(0).clamp_min(.02)
    x=(x-position)/scale
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(x.shape[-1],96),nn.GELU(),nn.Linear(96,32),nn.GELU(),nn.Linear(32,1)).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    rng=torch.Generator(device=args.device).manual_seed(seed+712)
    weight=(y==0).sum()/(y==1).sum().clamp_min(1)
    for _ in range(args.updates if steps is None else steps):
        ids=torch.randint(len(y),(128,),device=args.device,generator=rng)
        scores=model(x[ids])[:,0]
        loss=nn.functional.binary_cross_entropy_with_logits(scores,y[ids].float(),pos_weight=weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval(),position,scale


@torch.no_grad()
def score(fit_state,x):
    model,origin,scale=fit_state
    return model((x-origin)/scale)[:,0].sigmoid().cpu().numpy()


def threshold(prob,y,scenes,alpha):
    witnessed=y==1
    groups=np.unique(scenes[witnessed])
    lowest=np.array([prob[witnessed & (scenes==s)].min() for s in groups])
    index=int(np.floor((len(groups)+1)*alpha))
    level=float(np.sort(lowest)[index-1]) if index else 0.
    return level,len(groups)


def metric(prob,y,scenes,level):
    y=y.cpu().numpy()
    a,b=prob[y==1],prob[y==0]
    comparison=a[:,None]-b[None]
    auc=float(((comparison>0)+.5*(comparison==0)).mean()) if len(a) and len(b) else None
    warnings=prob<level
    return {"total":len(y),"unknown":int((y<0).sum()),"positives":len(a),"certificates":len(b),"auc":auc,
            "warnings_on_witnessed":int((warnings & (y==1)).sum()),
            "witnessed_scenes_with_warning":len(np.unique(scenes[warnings & (y==1)])),
            "witnessed_scenes":len(np.unique(scenes[y==1])),
            "detected_certificates":int((warnings & (y==0)).sum()),"warnings_on_unknown":int((warnings & (y<0)).sum())}


def trial(base,args,seed):
    index=SEEDS.index(seed)
    def build(offset,count,profiles):
        scenes,_=held_cases(seed,count,(38.,77.),True,generation_start=offset+5000*index,gains=(None,))
        return annotate(base,scenes,profiles,args,seed+offset)
    train_x,train_y,train_ids=build(290000,args.train,TRAIN_PROFILES)
    cal_x,cal_y,cal_ids=build(320000,args.calibrate,TRAIN_PROFILES)
    test_x,test_y,test_ids=build(350000,args.test,TRAIN_PROFILES)
    unseen_x,unseen_y,unseen_ids=build(350000,args.test,NOVEL_PROFILES)
    overlaps=np.intersect1d(train_ids,np.r_[cal_ids,test_ids,unseen_ids])
    if len(overlaps) or len(np.intersect1d(cal_ids,np.r_[test_ids,unseen_ids])):
        raise RuntimeError("The calibration or test layout overlaps a training layout")
    output={}
    for name in train_x:
        model=fit(train_x[name],train_y,args,seed+91)
        level,n=threshold(score(model,cal_x[name]),cal_y.cpu().numpy(),cal_ids,.05)
        output[name]={"cutoff":level,"calibration_scenes":n,
                      "same_profile":metric(score(model,test_x[name]),test_y,test_ids,level),
                      "unseen_profile":metric(score(model,unseen_x[name]),unseen_y,unseen_ids,level)}
    return {"methods":output,"train_examples":len(train_y),"train_known":int((train_y>=0).sum())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S33-tworoom-readout")
    parser.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS[:2])
    parser.add_argument("--train",type=int,default=96)
    parser.add_argument("--calibrate",type=int,default=42)
    parser.add_argument("--test",type=int,default=48)
    parser.add_argument("--updates",type=int,default=420)
    args=parser.parse_args()
    torch.set_num_threads(2)
    base=sv.load_model(args.bundle,"tworoom",args.device)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("visual_recovery_readout.py","tworoom_certificate.py","tworoom_recovery.py","tworoom_recovery_suite.py",
           "visual_two_probe.py","visual_actuator_context.py","visual_recovery_pipeline.py","unseen_actuator.py",
           "pusht_continual.py","pusht_data_bridge.py","pusht_witness.py","standard_visual.py","protection.py",
           "propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/visual_recovery_readout.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**{k:v for k,v in vars(args).items() if k!="bundle"},"seed":seed,
                                       "profiles_train":TRAIN_PROFILES,"profiles_unseen":NOVEL_PROFILES,"budgets":BUDGETS})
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
            print(seed,{m:(v["same_profile"]["auc"],v["unseen_profile"]["auc"]) for m,v in result["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
