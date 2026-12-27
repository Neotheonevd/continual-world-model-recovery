"""CartPole C12 update fork: margins, old-policy rescue labels and paired rollouts."""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import gymnasium
import numpy as np
import scipy
import torch
from torch.func import functional_call, grad, jvp, vmap

import audit_reachability as reach
import balance
import cartpole
from critical_margin import correct, select
from propagation import StepModel, batch_data, step
from protection import flatten, unpack
from run import write_json
from visual_data import failed

CFG = cartpole.CONFIG
T = CFG["mpc_steps"]
H = CFG["mpc_horizon"]
K = CFG["mpc_candidates"]
SCALES = (0., 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1.)
BANDS = (.001, .003, .01, .03)
DEVICE = "cpu"


def fork(seed):
    """Exactly the first adaptation branch of protection.trial with cartpole.sample."""
    torch.manual_seed(seed * 631 + 19)
    net = StepModel(CFG["width"]).to(DEVICE)
    params = dict(net.named_parameters())
    size = CFG["batch"]
    split = 1_000_003 * seed
    old, new = CFG["old_regimes"][0], CFG["future_regimes"][0]

    def sample(n, branches, cue, offset):
        return cartpole.sample("cartpole", CFG["horizon"], n, branches, cue, split + offset, DEVICE)

    def update(p, cue, n, offset):
        data = sample(size * n, 1, cue, offset)
        for k in range(n):
            p = step(net, p, data, k * size, size, CFG["lr"])
        return p

    base = update(params, old, CFG["train_steps"], 11)
    proposal = update(base, new, CFG["fork_steps"], 167)
    base = {k: value.detach() for k, value in base.items()}
    v = flatten(base)
    delta = flatten(proposal).detach() - v
    m = CFG["new_eval_groups"]
    val = batch_data(sample(m, 1, new, 211), 0, m)
    test = batch_data(sample(m, CFG["branches"], new, 293), 0, m)
    return net, base, v, delta, val, test


def groups(net, params, state, cue, pool):
    """Cost per plan. Min over plans having the same first action is taken outside."""
    n = pool.shape[1]
    return cartpole.cost(balance.path(net, params, state[:, None].expand(-1, n, -1),
                                      pool, cue[:, None].expand(-1, n, -1)))


def score_pairs(net, base, v, obs, cues, pair):
    costs = groups(net, unpack(v, base), obs, cues, pair)
    return costs[:, 1] - costs[:, 0]


def gradients(net, base, v, obs, cues, pair):
    def single(vector, s, c, bank):
        return score_pairs(net, base, vector, s[None], c[None], bank[None])[0]
    return vmap(grad(single), in_dims=(None, 0, 0, 0), chunk_size=64)(v, obs, cues, pair).detach()


def parts(n, size=160):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


class Cohort:
    """C12 physical starts and CEM noise indexed by (absolute time, episode)."""
    def __init__(self, net, base, env, count, seed, *, archive=True):
        self.net, self.base, self.env = net, base, env
        self.n = count
        self.init = cartpole.initial(count, np.random.default_rng(seed))
        self.cue = torch.full((count, 1), float(CFG["old_regimes"][0]))
        # Exact draw order of balance.plan when using an unchanging batch.
        rng = torch.Generator().manual_seed(seed + 401)
        self.draws = torch.randn(T, CFG["mpc_iterations"], count, K, H, 2, generator=rng)
        self.bank = torch.empty((T, count, K, H, 2)) if archive else None
        self.states = np.empty((T, count, 4))
        self.act = np.empty((T, count), dtype=np.int64)
        self.left = torch.empty((T, count), dtype=torch.long)
        self.ok = self.reference()
        self.ids = np.flatnonzero(self.ok)
        if not len(self.ids):
            raise ValueError("No surviving old episodes in this cohort.")

    @torch.no_grad()
    def plan(self, params, t, s, ids, frozen, save=False):
        actions = []
        for sl in parts(len(ids)):
            rows = ids[sl]
            state = torch.as_tensor(s[sl], dtype=torch.float32)
            if frozen:
                bank = self.bank[t, rows]
                values = groups(self.net, params, state, self.cue[rows], bank)
                pick = values.topk(6, largest=False).indices[:, 0]
            else:
                bank, pick = balance.plan(self.net, params, state, self.cue[rows], None, CFG,
                                          cartpole.cost, discrete=True,
                                          draws=self.draws[t, :, rows], return_pool=True)
            if save:
                self.left[t, rows] = pick
                if self.bank is not None:
                    self.bank[t, rows] = bank
            actions.append(bank[torch.arange(len(rows)), pick, 0, 0].numpy().astype(np.int64))
        return np.concatenate(actions)

    def reference(self):
        s = self.init.copy()
        alive = np.ones(self.n, dtype=bool)
        ids = np.arange(self.n)
        for t in range(T):
            self.states[t] = s
            self.act[t] = self.plan(self.base, t, s, ids, False, save=True)
            s = reach.advance(self.env, s, self.act[t])
            alive &= ~failed("cartpole", s)
        return alive

    @torch.no_grad()
    def margins(self, v, d):
        """Differentiate old winners in the two first-action groups at old histories."""
        n = len(self.ids)
        self.right = torch.zeros_like(self.left)
        self.m = np.full((T, self.n), np.inf)
        self.dm = np.zeros_like(self.m)
        self.ties = 0
        self.missing = 0
        for sl in parts(n * T, 512):
            loc = np.arange(sl.start, sl.stop)
            t, rows = loc // n, self.ids[loc % n]
            bank = self.bank[t, rows]
            obs = torch.as_tensor(self.states[t, rows], dtype=torch.float32)
            costs = groups(self.net, self.base, obs, self.cue[rows], bank)
            mask = bank[:, :, 0, 0] == torch.as_tensor(self.act[t, rows])[:, None]
            available = ~mask.all(1)
            self.missing += int((~available).sum())
            right = costs.masked_fill(mask, torch.inf).argmin(1)
            left = self.left[t, rows]
            self.right[t, rows] = right
            idx = torch.arange(len(t))
            pair = bank[idx[:, None], torch.stack((left, right), dim=1)]
            margin = costs[idx, right] - costs[idx, left]
            if available.any() and float(margin[available].min()) < -1.e-5:
                raise AssertionError("Old reference and bank scores disagree")
            self.ties += int((available & (margin <= 0)).sum())
            def gaps(x):
                return score_pairs(self.net, self.base, x, obs, self.cue[rows], pair)
            _, deriv = jvp(gaps, (v,), (d,))
            use = (available & (margin > 0)).numpy()
            self.m[t[use], rows[use]] = margin.numpy()[use]
            self.dm[t[use], rows[use]] = deriv.numpy()[use]
        return self

    def pairs(self, t, rows):
        bank = self.bank[t, rows]
        picks = torch.stack((self.left[t, rows], self.right[t, rows]), dim=1)
        pair = bank[torch.arange(len(t))[:, None], picks]
        return torch.as_tensor(self.states[t, rows], dtype=torch.float32), self.cue[rows], pair

    def rollout(self, params, frozen=False, *, all_starts=False):
        """Execute the complete policy. First disagreement is measured on the common prefix."""
        s = self.init.copy()
        alive = np.ones(self.n, dtype=bool) if all_starts else self.ok.copy()
        first = np.full(self.n, T, dtype=int)
        for t in range(T):
            rows = np.flatnonzero(alive)
            if not len(rows):
                break
            a = self.plan(params, t, s[rows], rows, frozen)
            diff = (first[rows] == T) & (a != self.act[t, rows])
            first[rows[diff]] = t
            s[rows] = reach.advance(self.env, s[rows], a)
            alive[rows] = ~failed("cartpole", s[rows])
        return first, self.ok & ~alive, int((~self.ok & alive).sum())

    def labels(self, needed, frozen):
        """Force opposite action once, then use the old policy. Batch suffixes by absolute time."""
        if np.any(needed[:, ~self.ok]):
            raise ValueError("Labels require successful reference trajectories.")
        out = np.zeros_like(needed)
        born = np.empty(0, dtype=int)
        ids = np.empty(0, dtype=int)
        states = np.empty((0, 4))
        for t in range(T):
            if len(ids):
                actions = self.plan(self.base, t, states, ids, frozen)
                states = reach.advance(self.env, states, actions)
            start = np.flatnonzero(needed[t])
            if len(start):
                alt = reach.advance(self.env, self.states[t, start], -self.act[t, start])
                born = np.r_[born, np.full(len(start), t, dtype=int)]
                ids = np.r_[ids, start]
                states = np.vstack((states, alt))
            dead = failed("cartpole", states)
            out[born[dead], ids[dead]] = True
            ids, born, states = ids[~dead], born[~dead], states[~dead]
        return out


def projection(co, b, v, d, args):
    # Exclude uncovered or tied comparisons. Never silently assign a rescue label to them.
    t, r = np.where(b & np.isfinite(co.m))
    priority = -co.dm[t, r] / co.m[t, r]
    ix = np.argsort(-priority, kind="stable")[:args.max_rows]
    t, r = t[ix], r[ix]
    if len(r):
        pairs = co.pairs(t, r)
        matrix = gradients(co.net, co.base, v, *pairs)
        slope_error = float(np.max(np.abs((matrix @ d).numpy() - co.dm[t, r])))
        if slope_error > 5e-4:
            raise AssertionError(f"JVP disagreement {slope_error}")
    else:
        matrix = torch.empty((0, len(v)))
        slope_error = 0.
    x, cert = correct(d.numpy(), co.m[t, r], matrix.numpy(), np.ones(len(r)),
                      len(co.ids), args.strength, keep=.25, floor=args.floor, tolerance=1e-8)
    x = torch.as_tensor(x, dtype=d.dtype)
    if x.norm() > d.norm() + 1.e-5:
        raise AssertionError("Correction increased parameter displacement")
    cert.update(total_harmful=int(b.sum()), slope_error=slope_error,
                relative_norm=float(x.norm()/d.norm()), cosine=float(torch.cosine_similarity(x, d, dim=0)))
    return x, cert


def coefficient(co, b):
    return {str(e): dict(rows=int((b & (co.m <= e)).sum()),
                         C=float(np.maximum(-co.dm, 0)[b & (co.m <= e)].sum()/(len(co.ids)*e)))
            for e in BANDS}


def compare_scales(co, v, d, frozen):
    # No test labels are used for fitting, candidate construction or selection.
    cache = []
    needed = np.zeros_like(co.m, dtype=bool)
    for a in SCALES:
        p = unpack(v + a*d, co.base)
        first, loss, recovered = co.rollout(p, frozen, all_starts=True)
        if a == 0 and (np.any(first != T) or loss.any() or recovered):
            raise AssertionError("Unchanged model did not reproduce the old actions")
        crossings = co.m + a*co.dm < 0
        needed |= crossings
        changed = co.ok & (first < T)
        needed[first[changed], np.flatnonzero(changed)] = True
        cache.append((a, first, loss, recovered, crossings))
    b = co.labels(needed, frozen)
    metrics = {}
    for a, first, loss, recovered, crossings in cache:
        predicted = np.where(crossings.any(axis=0), crossings.argmax(axis=0), T)
        changed = co.ok & (first < T)
        single = np.zeros(co.n, dtype=bool)
        single[changed] = b[first[changed], np.flatnonzero(changed)]
        linear = (b & crossings).any(axis=0)
        harm = int(loss.sum())
        downstream = int((loss & ~single).sum())
        repairs = int((~loss & single).sum())
        assert harm == int(single.sum()) + downstream - repairs
        metrics[str(a)] = dict(failed=harm, recovered=recovered, switched=int(changed.sum()),
                               S=int((b & crossings).sum()), linear_any=int(linear.sum()),
                               linear_tp=int((linear & loss).sum()),
                               first_wrong=int(((predicted != first) & co.ok).sum()),
                               single=int(single.sum()), later_loss=downstream, repair=repairs,
                               mismatch=downstream+repairs, two_linear=int((crossings.sum(0)>=2).sum()))
    return metrics


def prediction_mse(net, p, data):
    x, a, c, target = data
    with torch.no_grad():
        return float((functional_call(net, p, (x, a, c)) - target).square().mean())


def viability(net, base, v, d, val, seed):
    # Baseline from C12 with the same support seed and adaptation budget.
    params = (v+d).requires_grad_()
    x, a, c, target = val
    loss = (functional_call(net, unpack(params, base), (x, a, c)) - target).square().mean()
    grad_loss = torch.autograd.grad(loss, params)[0].detach()
    gain = max(0., prediction_mse(net, base, val) - loss.item())
    adaptation = -grad_loss, -grad_loss.dot(d)-CFG["adaptation_tolerance"]*gain
    support = cartpole.sample("cartpole", CFG["horizon"], CFG["anchor_size"], CFG["branches"],
                              CFG["old_regimes"][0], seed*1_000_003+23, DEVICE)
    return balance.select_and_project(net, base, d, support, adaptation, CFG, "viability",
                                      risk_fn=cartpole.risk, cost_fn=cartpole.cost)[0]


def info(co):
    return dict(n=co.n, survived=len(co.ids), missing=co.missing, ties=co.ties)


def trial(seed, args):
    start = time.perf_counter()
    def log(txt):
        print(f"seed {seed} {time.perf_counter()-start:.1f}s {txt}", flush=True)
    net, base, v, d, val, test = fork(seed)
    env = cartpole.create(CFG["old_regimes"][0])
    try:
        equation_error = reach.verify([env], seed)
        # Three mutually disjoint independent draws, also separate from C12 offline data.
        def sample(n, stream, archive=True):
            return Cohort(net, base, env, n, 10_000_019*seed + stream, archive=archive)
        fit = sample(args.train, 107).margins(v, d)
        result = dict(seed=seed, fit=info(fit), simulator_error=equation_error, d_norm=float(d.norm()))
        labels = fit.labels(np.isfinite(fit.m), frozen=False)
        corrected, result["solver"] = projection(fit, labels, v, d, args)
        result["cem_coeff"] = coefficient(fit, labels)
        fixed = fit.labels(np.isfinite(fit.m), frozen=True)
        result["fixed_coeff"] = coefficient(fit, fixed)
        del fit
        def mse(z, data):
            return prediction_mse(net, unpack(v+z, base), data)
        grid = np.linspace(0., 1., 41)
        target = mse(corrected, val)
        ratio = float(grid[np.argmin([abs(mse(a*d, val)-target) for a in grid])])
        vectors = {"hold": torch.zeros_like(d), "full": d, "critical": corrected,
                   "scale_mse": ratio*d, "scale_norm": float(corrected.norm()/d.norm())*d,
                   "viability": viability(net, base, v, d, val, seed)}
        result["matched_scale"] = ratio
        log(f"fitted {result['solver']}")
        # Freeze the candidate list before opening calibration episodes.
        cal = sample(args.cal, 211, archive=False)
        failures = [np.zeros(len(cal.ids), dtype=bool)]
        for name, z in list(vectors.items())[1:]:
            y = cal.rollout(unpack(v+z, base))[1]
            failures.append(y[cal.ids])
        utilities = [-mse(z, val) for z in vectors.values()]
        i, gate = select(np.column_stack(failures), utilities, risk=args.risk, delta=.05)
        gate.update(chosen=list(vectors)[i], columns=list(vectors), old_success=len(cal.ids))
        result["gate"] = gate
        del cal
        log(f"selected {gate['chosen']}")
        held = sample(args.test, 389).margins(v, d)
        result["test"] = info(held)
        for key in ("fixed", "cem"):
            result[key] = compare_scales(held, v, d, frozen=(key=="fixed"))
            log(f"{key} failures {[r['failed'] for r in result[key].values()]}/{len(held.ids)}")
        methods = {}
        for name, z in vectors.items():
            if name in ("hold", "full"):
                stats = result["cem"]["0.0" if name == "hold" else "1.0"]
                lost, gained = stats["failed"], stats["recovered"]
            else:
                _, loss, gained = held.rollout(unpack(v+z, base), all_starts=True)
                lost = int(loss.sum())
            methods[name] = dict(lost=lost, gained=gained, failure=held.n-len(held.ids)+lost-gained,
                                 new_mse=mse(z, test), val_mse=mse(z, val), norm=float(z.norm()))
        methods["selected"] = methods[gate["chosen"]]
        result["methods"] = methods
        result["seconds"] = time.perf_counter()-start
        log(f"CEM old losses {[(k, r['lost']) for k,r in methods.items()]}")
        return result
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs/C12-critical-update"))
    p.add_argument("--seeds", nargs="+", type=int, default=CFG["seeds"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--train", type=int, default=160)
    p.add_argument("--cal", type=int, default=192)
    p.add_argument("--test", type=int, default=384)
    p.add_argument("--max-rows", type=int, default=192)
    p.add_argument("--strength", type=float, default=.1)
    p.add_argument("--floor", type=float, default=.0001)
    p.add_argument("--risk", type=float, default=.1)
    args = p.parse_args()
    if min(args.threads, args.train, args.cal, args.test, args.max_rows)<1:
        p.error("Counts must be positive")
    torch.set_num_threads(args.threads)
    sources = ("cartpole_critical.py","critical_margin.py","cartpole.py","balance.py","audit_reachability.py",
               "visual_data.py","audit_recovery.py","visual_pilot.py","visual_continual.py","continual.py",
               "protection.py","propagation.py","adaptation.py","run.py")
    hashes = {s: hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest() for s in sources}
    for seed in args.seeds:
        folder = args.runs / f"cartpole-{seed}"
        folder.mkdir(parents=True, exist_ok=False)
        cfg = {**vars(args), "runs": str(args.runs), "seed": seed, "stage":0, "C12":CFG,
               "bands":BANDS, "scales":SCALES}
        write_json(folder/"config.json", cfg)
        meta = dict(command=sys.argv, sources=hashes, status="running", torch=torch.__version__,
                    gymnasium=gymnasium.__version__, numpy=np.__version__, scipy=scipy.__version__,
                    hardware="CPU", python=platform.python_version(), started=datetime.now(timezone.utc).isoformat())
        write_json(folder/"metadata.json", meta)
        try:
            write_json(folder/"metrics.json", trial(seed,args))
            meta["status"]="ok"
        except Exception as e:
            meta.update(status="error", error=repr(e))
            raise
        finally:
            meta["ended"]=datetime.now(timezone.utc).isoformat()
            write_json(folder/"metadata.json",meta)


if __name__ == "__main__":
    main()

