"""Match shrinkage to correction on actual new-regime closed-loop validation success."""
import argparse
from pathlib import Path
import numpy as np
import torch

from cartpole_critical_stages import RegimeCohort, build_rows, correction, tally
from cartpole_search_critical import CFG, SEEDS, SOURCE_NAMES, stage_forks, run_record
from cartpole_critical import prediction_mse
from protection import unpack
import cartpole


def trial(seed,stage,net,base,v,d,val,test):
    visited=CFG["old_regimes"][:stage+1]
    new=CFG["future_regimes"][stage]
    envs=[]
    def cohort(cue,count,split,index,archive):
        env=cartpole.create(cue)
        envs.append(env)
        scene=50_000_017*seed+81013*stage+7109*index+split
        return RegimeCohort(net,base,env,cue,count,scene,archive)
    try:
        # Reconstruct the frozen H3 direction using exactly the same development data.
        fit=[cohort(cue,144//len(visited),1001,i,True)for i,cue in enumerate(visited)]
        rows=build_rows(fit,v,d)
        corrected,cert=correction(fit,rows,v,d,min(192,sum(r[-1]for r in rows)),.1,.0001,True)
        del fit,rows
        def params(z):
            return unpack(v+z,base)
        def mse(z,data):
            return prediction_mse(net,params(z),data)
        # Freeze the new-domain closed-loop matching on independent validation scenes.
        validation=cohort(new,192,4001,len(visited),False)
        target=tally(validation,params(corrected))["success"]
        grid=np.linspace(0.,1.,17)
        scores=[tally(validation,params(a*d))["success"]for a in grid]
        ratio=float(grid[np.argmin(np.abs(np.asarray(scores)-target))])
        msegrid=np.linspace(0.,1.,41)
        msescale=float(msegrid[np.argmin([abs(mse(a*d,val)-mse(corrected,val))for a in msegrid])])
        vectors=dict(hold=torch.zeros_like(d),full=d,critical=corrected,
                     scale_new=ratio*d,scale_mse=msescale*d)
        del validation
        old=[cohort(cue,288//len(visited),5001,i,False)for i,cue in enumerate(visited)]
        new_test=cohort(new,192,6001,len(visited),False)
        results={}
        for key,z in vectors.items():
            p=params(z)
            records=[dict(cue=cue,**tally(co,p))for cue,co in zip(visited,old)]
            results[key]=dict(old=records,new=tally(new_test,p),new_mse=mse(z,test),norm=float(z.norm()))
        return dict(seed=seed,stage=stage,fit_solver=cert,grid=grid.tolist(),
                    new_val_n=192,new_val_target=target,new_val_scores=scores,new_matched_scale=ratio,
                    mse_matched_scale=msescale,methods=results)
    finally:
        for env in envs:
            env.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,default=Path("runs/C12-R2-match-control"))
    ap.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    for seed in args.seeds:
        for stage,net,base,v,d,val,test in stage_forks(seed):
            if stage!=2:
                continue
            record=run_record(args.runs/f"cartpole-{seed}-s2",
                       dict(seed=seed,stage=stage,C12=CFG,train=144,old_test=288,new_val=192,
                            new_test=192,steps=17,threads=args.threads),
                       lambda:trial(seed,stage,net,base,v,d,val,test),
                       sources=SOURCE_NAMES+("cartpole_critical_stages.py","cartpole_critical_match_control.py"))
            print(seed,"target",record["new_val_target"],"matched",
                  record["new_matched_scale"],{k:[sum(t["lost"]for t in r["old"]),r["new"]["success"]]
                       for k,r in record["methods"].items()},round(record["seconds"],1),flush=True)


if __name__=="__main__":
    main()
