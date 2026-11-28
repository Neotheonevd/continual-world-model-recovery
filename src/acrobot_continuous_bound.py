"""Enclose finite-horizon recoverability for Acrobot with continuous torque."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

from mpmath import iv
import numpy as np

from acrobot_recovery import advance_torque, environment, height, peaks, sample, verify
from run import write_json


HORIZONS=(1,2,3)
TOLERANCE=1e-8
SEEDS=(3001,3011)


def bounds(x):
    return float(np.nextafter(float(x.a),-np.inf)),float(np.nextafter(float(x.b),np.inf))


def interval(low,high):
    return iv.mpf([float(low),float(high)])


def derivative(env,q,torque):
    a,b,w1,w2=q
    m1,m2=env.LINK_MASS_1,env.LINK_MASS_2
    l,c1,c2=env.LINK_LENGTH_1,env.LINK_COM_POS_1,env.LINK_COM_POS_2
    inertia=env.LINK_MOI
    sn,cs=iv.sin(b),iv.cos(b)
    d1=m1*c1**2+m2*(l*l+c2**2+2*l*c2*cs)+2*inertia
    d2=m2*(c2**2+l*c2*cs)+inertia
    phi2=m2*c2*9.8*iv.cos(a+b-iv.pi/2)
    phi1=-m2*l*c2*(w2**2+2*w2*w1)*sn+(m1*c1+m2*l)*9.8*iv.cos(a-iv.pi/2)+phi2
    natural=m2*c2**2+inertia-d2**2/d1
    low,high=bounds(natural)
    denom=interval(max(.37*inertia,low),max(.37*inertia,high))
    dd2=(torque+d2/d1*phi1-m2*l*c2*w1**2*sn-phi2)/denom
    dd1=-(d2*dd2+phi1)/d1
    return w1,w2,dd1,dd2


def rk4(env,q,u):
    delta=env.dt
    k1=derivative(env,q,u)
    k2=derivative(env,tuple(x+delta*k/2 for x,k in zip(q,k1,strict=True)),u)
    k3=derivative(env,tuple(x+delta*k/2 for x,k in zip(q,k2,strict=True)),u)
    k4=derivative(env,tuple(x+delta*k for x,k in zip(q,k3,strict=True)),u)
    step=tuple(x+delta/6*(a+2*b+2*c+d) for x,a,b,c,d in zip(q,k1,k2,k3,k4,strict=True))
    outcome=[]
    for x,limit in zip(step,(np.inf,np.inf,env.MAX_VEL_1,env.MAX_VEL_2),strict=True):
        lo,hi=bounds(x)
        outcome.append(interval(np.clip(lo-TOLERANCE,-limit,limit),np.clip(hi+TOLERANCE,-limit,limit)))
    return tuple(outcome)


def upper_height(env,initial,horizon,divisions):
    legal=max(abs(torque) for torque in env.AVAIL_TORQUE)
    grid=np.linspace(-legal,legal,divisions+1)
    complete=interval(-legal,legal)
    max_height=-2.
    for left,right in zip(grid[:-1],grid[1:],strict=True):
        q=tuple(interval(x-TOLERANCE,x+TOLERANCE) for x in initial)
        for u in (interval(left,right),*(complete,)*(horizon-1)):
            q=rk4(env,q,u)
            current=-iv.cos(q[0])-iv.cos(q[0]+q[1])
            max_height=max(max_height,bounds(current)[1])
            if max_height>=2:
                return 2.
    return max_height


def randomly_witness(env,states,horizon,seed):
    rng=np.random.default_rng(seed)
    q=np.repeat(states[:,None],48,axis=1)
    limit=max(abs(torque) for torque in env.AVAIL_TORQUE)
    success=np.zeros(q.shape[:-1],dtype=bool)
    for _ in range(horizon):
        q=advance_torque(env,q,rng.uniform(-limit,limit,size=success.shape))
        success |= height(q)>1
    return success.any(-1)


def trial(args,seed):
    output={}
    iv.dps=32
    for mass,strength in ((1.,1.),(1.55,1.2)):
        env=environment(mass,strength)
        try:
            error=verify(env,seed)
            all_starts,_,_=sample(env,2500,seed+711)
            best=peaks(env,all_starts,max(HORIZONS)).max(-1)
            selected=np.flatnonzero(np.abs(best-1)<.15)[:args.scenes]
            if len(selected)!=args.scenes:
                raise RuntimeError("Could not sample the requested near-frontier states")
            states=all_starts[selected]
            results={}
            for horizon in HORIZONS:
                anchor=peaks(env,states,horizon).max(-1)>1
                random=randomly_witness(env,states,horizon,seed+331+horizon)
                limits=np.array([upper_height(env,s,horizon,args.divisions) for s in states])
                impossible=limits<=1-TOLERANCE
                witnessed=anchor|random
                if (impossible & witnessed).any():
                    raise RuntimeError("A physical witness contradicts the continuous enclosure")
                results[str(horizon)]={"impossible":impossible.astype(int).tolist(),"tested_upper_height":limits.tolist(),
                                       "discrete_witness":anchor.astype(int).tolist(),"continuous_witness":random.astype(int).tolist(),
                                       "unknown":(~(impossible|witnessed)).astype(int).tolist()}
            output[str(mass)]={"horizons":results,"simulator_error":error,"states":states.tolist()}
        finally:
            env.close()
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S42-acrobot-continuous-bound")
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    parser.add_argument("--scenes",type=int,default=96)
    parser.add_argument("--divisions",type=int,default=4)
    args=parser.parse_args()
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    files=("acrobot_continuous_bound.py","acrobot_recovery.py","actor_recovery_update.py","audit_reachability.py",
           "audit_recovery.py","cartpole.py","visual_data.py","visual_pilot.py","visual_continual.py","balance.py",
           "continual.py","protection.py","propagation.py","run.py")
    sources={}
    for name in files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    (root/"plan.md").write_bytes(Path("configs/acrobot_continuous_bound.md").read_bytes())
    for seed in args.seeds:
        part=root/str(seed)
        part.mkdir()
        write_json(part/"config.json",{**vars(args),"seed":seed})
        meta={"sources":sources,"status":"running","started":datetime.now(timezone.utc).isoformat(),
              "command":sys.argv,"hardware":"CPU"}
        write_json(part/"metadata.json",meta)
        started=time.perf_counter()
        try:
            result=trial(args,seed)
            elapsed=time.perf_counter()-started
            write_json(part/"metrics.json",{"profiles":result,"seconds":elapsed})
            meta["status"]="ok"
            print(seed,{m:{h:[sum(v["impossible"]),sum(v["unknown"])] for h,v in row["horizons"].items()}
                        for m,row in result.items()},round(elapsed,1),flush=True)
        except Exception as error:
            meta.update(status="error",error=repr(error))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json",meta)


if __name__=="__main__":
    main()
