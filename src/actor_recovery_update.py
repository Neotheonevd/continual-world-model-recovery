"""Isolate policy forgetting and test exact recovery-aware action preference replay."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

import audit_reachability as reach
import cartpole
from run import write_json
import visual_data as vd


SEEDS = (2309,2311,2333,2339,2341,2347,2351,2357)
DEADLINE = 12
METHODS = ("ft","er","mir","ewc","mir_distill","mir_recovery")
SCALE = np.array([2.4, .21, 1., 1.])


def physics(multiplier,gravity=1.,pole_mass=1.):
    env = cartpole.create(0.)
    env.force_mag *= multiplier
    env.gravity *= gravity
    env.masspole *= pole_mass
    env.total_mass = env.masscart+env.masspole
    env.polemass_length = env.masspole*env.length
    return env


def observation(q, previous, issued, remaining):
    prior = (q-previous)/np.array([.07,.04,.22,.35])
    t = np.broadcast_to(np.asarray(remaining) / DEADLINE, q.shape[:-1])
    return np.column_stack((q/SCALE, prior, issued, t))


def measured(features,rng,noise):
    if noise:
        features[:,:8] += rng.normal(0,noise,(len(features),8))
    return features


def starts(env,rng,count):
    previous = cartpole.initial(count,rng)
    action = rng.choice((-1,1),count)
    state = reach.advance(env,previous,action)
    live = ~vd.failed("cartpole",state)
    return state[live], previous[live], action[live]


def viable(env, states, budget):
    if not len(states):
        return np.empty((0,2),dtype=bool)
    return np.concatenate([reach.enumerate_first(env,chunk,budget)
                           for chunk in np.array_split(states, (len(states)+31)//32)])


def collect(env, seed, count, device, noise):
    rng = np.random.default_rng(seed)
    state, previous, action = starts(env,rng,count)
    horizon = rng.integers(6,DEADLINE+1,len(state))
    admissible = np.zeros((len(state),2),dtype=bool)
    for budget in np.unique(horizon):
        mask = horizon==budget
        admissible[mask] = viable(env,state[mask],int(budget))
    possible = admissible.any(-1)
    state, previous, action, horizon, admissible = [x[possible] for x in (state,previous,action,horizon,admissible)]
    preference = (state @ np.array([.5,18.,1.,4.]) * env.force_mag >= 0).astype(np.int64)
    critical = admissible.sum(-1)==1
    preference[critical] = admissible[critical].argmax(-1)
    features = measured(observation(state,previous,action,horizon),rng,noise)
    return (torch.as_tensor(features,device=device,dtype=torch.float32),
            torch.as_tensor(preference,device=device),
            torch.as_tensor(critical,device=device))


def train(actor,fresh,memory,method,args,seed,reference=None,fisher=None):
    cross_entropy = nn.functional.cross_entropy
    optimizer = torch.optim.AdamW(actor.parameters(),lr=args.lr)
    device = fresh[0].device
    data_rng = torch.Generator(device=device).manual_seed(seed)
    memory_rng = torch.Generator(device=device).manual_seed(seed+713)
    replay_extra_rng = torch.Generator(device=device).manual_seed(seed+827)
    params = dict(actor.named_parameters())
    if reference is not None:
        prev = dict(reference.named_parameters())
    for _ in range(args.warmup if method=="pretrain" else args.updates):
        ids = torch.randint(len(fresh[0]),(args.batch,),generator=data_rng,device=device)
        loss = cross_entropy(actor(fresh[0][ids]),fresh[1][ids])
        if method in ("er","mir","mir_distill","mir_recovery","mir_legal_mass"):
            pool = torch.randperm(len(memory[0]),generator=memory_rng,device=device)[:args.batch*3]
            if method.startswith("mir"):
                gradient = torch.autograd.grad(loss,tuple(params.values()),retain_graph=True)
                with torch.no_grad():
                    virtual = {n:p-args.lr*g for (n,p),g in zip(params.items(),gradient)}
                    x,y = memory[0][pool],memory[1][pool]
                    increase = cross_entropy(functional_call(actor,virtual,x),y,reduction="none") - cross_entropy(actor(x),y,reduction="none")
                    pool = pool[increase.topk(min(args.batch,len(pool))).indices]
            else:
                pool = pool[:args.batch]
            loss = loss + args.replay * cross_entropy(actor(memory[0][pool]),memory[1][pool])
            if method in ("mir_distill","mir_recovery","mir_legal_mass"):
                extra = torch.randint(len(memory[0]),(args.batch*2,),generator=replay_extra_rng,device=device)
                x,y,is_critical = (z[extra] for z in memory[:3])
                scores = actor(x)
                if method=="mir_distill":
                    with torch.no_grad():
                        old_distribution = reference(x).softmax(-1)
                    extra_loss = nn.functional.kl_div(scores.log_softmax(-1),old_distribution,reduction="batchmean")
                elif method=="mir_legal_mass":
                    nonviable=memory[3][extra]
                    compatible=scores.masked_fill(nonviable,-torch.inf).logsumexp(-1)
                    extra_loss=(scores.logsumexp(-1)-compatible).mean()
                else:
                    good = scores.gather(1,y[:,None]).squeeze(1)
                    if len(memory)==4:
                        bad = scores.masked_fill(~memory[3][extra],-torch.inf).max(-1).values
                    else:
                        bad = scores.gather(1,(1-y)[:,None]).squeeze(1)
                    extra_loss = (torch.relu(args.margin+bad-good)*is_critical).sum()/is_critical.sum().clamp_min(1)
                loss = loss + args.weight*extra_loss
        elif method=="ewc":
            penalty = sum((fisher[n]*(p-prev[n]).square()).sum() for n,p in params.items())
            loss = loss + args.ewc*penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def diagonal_fisher(actor, memory):
    values = {name: torch.zeros_like(p) for name,p in actor.named_parameters()}
    for features, labels in zip(*memory[:2]):
        loss = nn.functional.cross_entropy(actor(features[None]),labels[None])
        for (name,p), grad in zip(actor.named_parameters(),torch.autograd.grad(loss,tuple(actor.parameters()))):
            values[name] += grad.detach().square() / len(memory[0])
    return values


def replay_settings(old,memory,reference,args,seed):
    settings = {name:(name,memory) for name in METHODS}
    if not args.allocation_test:
        return settings
    rng=torch.Generator(device=args.device).manual_seed(seed+431)
    order=torch.randperm(len(old[0]),device=args.device,generator=rng)
    frontier,common=order[old[2][order]],order[~old[2][order]]
    frontier_rows=torch.cat((frontier[:args.memory//2],common[:args.memory-args.memory//2]))
    if len(frontier_rows)!=args.memory:
        raise RuntimeError("Insufficient certified frontier samples")
    with torch.no_grad():
        logits=reference(old[0])
        best=logits.topk(2).values
        ambiguity=(best[:,0]-best[:,1]).abs()
        hard_rows=torch.cat((ambiguity.topk(args.memory//2,largest=False).indices,
                             order[args.memory//2:args.memory]))
        hard_rows=torch.unique(hard_rows,sorted=False)
        eligible=~torch.isin(order,hard_rows)
        hard_rows=torch.cat((hard_rows,order[eligible][:args.memory-len(hard_rows)]))
    certified=tuple(x[frontier_rows] for x in old)
    hard=tuple(x[hard_rows] for x in old)
    settings.update({"mir_frontier_sampling":("mir",certified),"mir_hard_sampling":("mir",hard),
                     "mir_frontier_recovery":("mir_recovery",certified)})
    if getattr(args,"combine_distill",False):
        settings.update({"mir_frontier_distill":("mir_distill",certified),"mir_hard_distill":("mir_distill",hard)})
    return settings


@torch.no_grad()
def evaluate(actor,env,initial,seed,device,noise):
    state, previous, last = (x.copy() for x in initial)
    rng = np.random.default_rng(seed)
    measurements = np.random.default_rng(seed+12321)
    exact = viable(env,state,DEADLINE)
    initially = exact.any(-1)
    alive = np.ones(len(state),dtype=bool)
    first_lost = np.full(len(state),-1,dtype=int)
    death = np.full(len(state),-1,dtype=int)
    opportunities = lost = 0
    for t in range(DEADLINE):
        rows = np.flatnonzero(alive)
        if not len(rows):
            break
        inputs = measured(observation(state,previous,last,DEADLINE-t),measurements,noise)[rows]
        if actor is None:
            picked = rng.integers(0,2,len(rows))
        else:
            picked = actor(torch.as_tensor(inputs,device=device,dtype=torch.float32)).argmax(-1).cpu().numpy()
        can_choose = exact[rows].any(-1)
        now_lost = can_choose & ~exact[rows,picked]
        first_lost[rows[now_lost]] = t+1
        opportunities += int(can_choose.sum())
        lost += int(now_lost.sum())
        previous[rows] = state[rows]
        last[rows] = 2*picked-1
        state[rows] = reach.advance(env,state[rows],last[rows])
        dead = vd.failed("cartpole",state[rows])
        death[rows[dead]] = t+1
        alive[rows[dead]] = False
        if t+1 < DEADLINE:
            exact[alive] = viable(env,state[alive],DEADLINE-t-1)
    if np.any(alive & (first_lost>=0)):
        raise RuntimeError("An enumerated dead end had a successful continuation")
    return {"success":alive.astype(int).tolist(),"initially_feasible":initially.astype(int).tolist(),
            "first_irreversible":first_lost.tolist(),"death_step":death.tolist(),
            "decision_opportunities":opportunities,"lost_decisions":lost}


def trial(args,seed):
    drift = {"polarity":(-1.20,1.,1.),"softer_heavier":(.40,1.35,1.25),"reverse_heavier":(-.65,1.25,1.40)}
    ports = [physics(.80),physics(*drift[args.shift])]
    try:
        integration_error = reach.verify(ports,seed)
        old, fresh = (collect(env,seed+offset,args.examples,args.device,args.observation_noise)
                      for env,offset in zip(ports,(31073,41243)))
        memory = tuple(x[:args.memory] for x in old)
        split = [starts(env,np.random.default_rng(seed+92387),args.trials) for env in ports]
        torch.manual_seed(seed)
        reference = nn.Sequential(nn.Linear(old[0].shape[-1],64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2)).to(args.device)
        train(reference,old,None,"pretrain",args,seed+97)
        fisher = diagonal_fisher(reference,memory)
        fits = {"old":reference,"random":None}
        seconds = {}
        settings = replay_settings(old,memory,reference,args,seed)
        for name,(method,buffer) in settings.items():
            started=time.perf_counter()
            fits[name] = copy.deepcopy(reference)
            train(fits[name],fresh,buffer,method,args,seed+311,reference,fisher)
            seconds[name] = time.perf_counter()-started
        policies = {name:{domain:evaluate(actor,env,initial,seed+71,args.device,args.observation_noise)
                          for domain,env,initial in zip(("old","new"),ports,split)}
                    for name,actor in fits.items()}
        return {"methods":policies,"train_seconds":seconds,"old_examples":len(old[0]),"fresh_examples":len(fresh[0]),
                "memory_critical":{name:int(buffer[2].sum()) for name,(_,buffer) in settings.items()},
                "memory_bytes":sum(x.numel()*x.element_size() for x in memory),
                "integration_error":integration_error}
    finally:
        for env in ports:
            env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="S21-cartpole-actor-recovery")
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    parser.add_argument("--examples",type=int,default=3400)
    parser.add_argument("--trials",type=int,default=240)
    parser.add_argument("--memory",type=int,default=384)
    parser.add_argument("--warmup",type=int,default=600)
    parser.add_argument("--updates",type=int,default=500)
    parser.add_argument("--batch",type=int,default=48)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--replay",type=float,default=.5)
    parser.add_argument("--weight",type=float,default=.25)
    parser.add_argument("--margin",type=float,default=.8)
    parser.add_argument("--ewc",type=float,default=60.)
    parser.add_argument("--observation-noise",type=float,default=0.)
    parser.add_argument("--allocation-test",action="store_true")
    parser.add_argument("--combine-distill",action="store_true")
    parser.add_argument("--shift",choices=("polarity","softer_heavier","reverse_heavier"),default="polarity")
    args=parser.parse_args()
    torch.set_num_threads(2)
    root=Path("runs")/args.name
    root.mkdir(parents=True,exist_ok=False)
    source_files=("actor_recovery_update.py","audit_reachability.py","audit_recovery.py","cartpole.py","visual_data.py",
                  "visual_pilot.py","visual_continual.py","balance.py","continual.py","protection.py","propagation.py","run.py")
    sources={}
    for name in source_files:
        raw=Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name]=hashlib.sha256(raw).hexdigest()
    plan="actor_recovery_memory" if args.allocation_test else "actor_recovery_update"
    if args.shift!="polarity":
        plan="actor_recovery_drift"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        folder=root/str(seed)
        folder.mkdir()
        write_json(folder/"config.json",{**vars(args),"seed":seed,"deadline":DEADLINE})
        metadata={"status":"running","sources":sources,"command":sys.argv,"torch":torch.__version__,
                  "started":datetime.now(timezone.utc).isoformat(),"hardware":args.device}
        write_json(folder/"metadata.json",metadata)
        started=time.perf_counter()
        try:
            result=trial(args,seed)
            elapsed=time.perf_counter()-started
            write_json(folder/"metrics.json",{**result,"seconds":elapsed})
            metadata["status"]="ok"
            print(seed,{m:[sum(v[d]["success"]) for d in ("old","new")] for m,v in result["methods"].items()},
                  round(elapsed,1),flush=True)
        except Exception as error:
            metadata.update(status="error",error=repr(error))
            raise
        finally:
            metadata["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(folder/"metadata.json",metadata)


if __name__=="__main__":
    main()
