"""Secondary 12-step physical frontier audit for the C12 state-based world model."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import jvp

from cartpole_critical import (CFG, H, K, SCALES, balance, cartpole, failed, fork, groups, parts,
                               reach, unpack, write_json)


def frontier(env, n, seed):
    s = cartpole.initial(n, np.random.default_rng(seed))
    # A constructive witness for BOTH first actions lets us skip easy states.
    # Failure of the witness never certifies impossibility. All remaining cases
    # require complete enumeration, including termination on the first step.
    possible = np.ones((n, 2), dtype=bool)
    for i, a in enumerate((-1, 1)):
        q = reach.advance(env, s, a)
        possible[:, i] &= ~failed("cartpole", q)
        for _ in range(1, H):
            q = reach.advance(env, q, np.where(q[:, 1]+.20*q[:, 3] > 0, 1., -1.))
            possible[:, i] &= ~failed("cartpole", q)
    ids = np.flatnonzero(~possible.all(axis=1))
    for sl in parts(len(ids), 96):
        j = ids[sl]
        exact = reach.enumerate_first(env, s[j], H)
        assert not (possible[j] & ~exact).any()
        possible[j] = exact
    # Regression check for the witness shortcut.
    assert np.array_equal(possible[:64], reach.enumerate_first(env, s[:64], H))
    one = possible.sum(1) == 1
    return s[one], possible[one], len(ids)


def counts(pred, truth):
    return dict(tp=int((pred & truth).sum()), fp=int((pred & ~truth).sum()),
                fn=int((~pred & truth).sum()), tn=int((~pred & ~truth).sum()))


@torch.no_grad()
def measure(net, base, v, d, s, viable, seed):
    zero = torch.Generator().manual_seed(seed)
    draws = torch.randn(CFG["mpc_iterations"], len(s), K, H, 2, generator=zero)
    keep, covered, gaps, speeds = [], [], [], []
    values = {str(a):[] for a in SCALES}
    for sl in parts(len(s)):
        obs = torch.as_tensor(s[sl], dtype=torch.float32)
        ctx = torch.full((len(obs), 1), CFG["old_regimes"][0])
        idx = torch.arange(len(obs))
        feasible = torch.as_tensor(viable[sl])
        def plan(p):
            return balance.plan(net,p,obs,ctx,None,CFG,cartpole.cost,discrete=True,
                                draws=draws[:, sl],return_pool=True)
        bank, old_index = plan(base)
        good = feasible.gather(1,(bank[:, :, 0, 0] > 0).long())
        old_ok = good[idx,old_index]
        def cost(x):
            return groups(net, unpack(x,base), obs,ctx,bank)
        z, dz = jvp(cost,(v,),(d,))
        l = z.masked_fill(~good,torch.inf).argmin(1)
        r = z.masked_fill(good,torch.inf).argmin(1)
        m = z[idx,r]-z[idx,l]
        speed = dz[idx,l]-dz[idx,r]
        use = old_ok & (~good).any(1) & (m>0)
        keep.append(old_ok)
        covered.append(use)
        gaps.append(m)
        speeds.append(speed)
        for a in SCALES:
            p = v + a*d
            C = cost(p)
            fixed = ~good[idx, C.topk(6, largest=False).indices[:,0]]
            new, j = plan(unpack(p,base))
            cem = ~feasible[idx,(new[idx,j,0,0]>0).long()]
            two = m < a*speed
            linear = z+a*dz
            all_plans = linear.masked_fill(good,torch.inf).amin(1) < linear.masked_fill(~good,torch.inf).amin(1)
            if a == 0:
                assert not (old_ok & (fixed | cem)).any()
            values[str(a)].append(torch.stack((fixed,cem,two,all_plans),1))
    old, eligible, m, speed = [torch.cat(x).numpy() for x in (keep,covered,gaps,speeds)]
    tests = {}
    roots = np.full(len(s),np.inf)
    pos = eligible & (speed>0)
    roots[pos] = m[pos]/speed[pos]
    for a, rows in values.items():
        all_data = torch.cat(rows).numpy()
        fixed, cem, two, all_plans = all_data[eligible].T
        assert np.array_equal(two, roots[eligible]<float(a))
        # Exploratory comparator. Match the number of warnings within each
        # training seed using the old gap alone, without seeing the test labels.
        naive = np.zeros_like(two)
        naive[np.argsort(m[eligible], kind="stable")[:int(two.sum())]] = True
        assert int(naive.sum()) == int(two.sum())
        tests[a] = dict(fixed=int(fixed.sum()),cem=int(cem.sum()),
                        missing_cem=int((old & ~eligible & all_data[:,1]).sum()),
                        two_fixed=counts(two,fixed), two_cem=counts(two,cem),
                        gap_fixed=counts(naive,fixed), gap_cem=counts(naive,cem),
                        all_fixed=counts(all_plans,fixed), all_cem=counts(all_plans,cem),
                        fixed_cem=counts(fixed,cem))
    return dict(old_viable=int(old.sum()), eligible=int(eligible.sum()),
                slopes_positive=int(pos.sum()),levels=tests)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds",nargs="+",type=int,default=CFG["seeds"])
    ap.add_argument("--starts",type=int,default=12288)
    ap.add_argument("--runs",type=Path,default=Path("runs/C12-critical-frontier"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    env = cartpole.create(CFG["old_regimes"][0])
    try:
        for seed in args.seeds:
            start = time.perf_counter()
            out = args.runs / f"cartpole-{seed}"
            out.mkdir(parents=True,exist_ok=False)
            net,base,v,d,_,_ = fork(seed)
            scene = seed*177013+233
            states, viable, exact = frontier(env,args.starts,scene)
            if not len(states):
                raise ValueError("Empty physical frontier, increase --starts")
            stats = measure(net,base,v,d,states,viable,scene+79)
            stats.update(seed=seed,starts=args.starts,enumerated=exact,frontier=len(states),
                         horizon=H,delta_norm=float(d.norm()),seconds=time.perf_counter()-start)
            write_json(out/"metrics.json",stats)
            write_json(out/"config.json",dict(seed=seed,scene=scene,starts=args.starts,scales=SCALES,
                                               horizon=H,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
            print(seed, len(states), stats["eligible"], stats["levels"]["1.0"]["two_fixed"],
                  stats["levels"]["1.0"]["two_cem"], round(stats["seconds"],1),flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
