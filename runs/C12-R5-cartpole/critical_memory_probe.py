"""Select fixed decision memories before drawing future SGD updates from new regimes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from cartpole_search_critical import SOURCE_NAMES, run_record
from critical_continual import (BATCH, PER_ACTION, PhysicalTask, Scene, cartpole, dataset,
                                model_for, params_at, propose)
from critical_margin import correct
from critical_signed_continual import SEEDS, row_gradients, signed_prox
from protection import flatten

METHODS = ("random", "near", "harm", "critical")
CUES = (-.60, -.15, .30, .78, .88)
GOALS = ((-.38,.38), (-.38,-.38), (.38,-.38), (.38,.38), (0.,.50))
CAPS = (2, 8, 32)
SOURCES = SOURCE_NAMES + ("critical_continual.py", "critical_signed_continual.py",
                          "critical_memory_probe.py")


class CountScene(Scene):
    def __init__(self, *args):
        super().__init__(*args)
        self.transitions = 0

    def advance(self, s, rows, actions):
        self.transitions += len(rows)
        return super().advance(s, rows, actions)


def future_task(family, i):
    task = PhysicalTask(family, i)
    task.cue = CUES[i]
    if family == "cartpole":
        task.close()
        task.env = cartpole.create(task.cue)
    else:
        theta = task.cue * np.pi / 2
        task.rotation = np.array([[np.cos(theta), -np.sin(theta)],
                                  [np.sin(theta), np.cos(theta)]])
        task.goal = np.asarray(GOALS[i], np.float32)
    return task


@torch.no_grad()
def pool(scene, net, base, rng):
    trace = scene.rollout(net, base, archive=True)
    n_success = int(trace["success"].sum())
    rows = []
    for j in scene.which:
        mask = trace["success"] & (scene.task_ids == j)
        t, ids = np.where((trace["actions"] >= 0) & mask[None, :])
        if len(t) > 160:
            take = rng.choice(len(t), 160, replace=False)
            t, ids = t[take], ids[take]
        for start in range(0, len(t), 128):
            a = slice(start, start + 128)
            times, episodes = t[a], ids[a]
            states = trace["states"][times, episodes]
            bank = scene.bank[times, episodes]
            scores = scene.costs(net, base, states, episodes, bank)
            for k, (time, episode) in enumerate(zip(times, episodes)):
                chosen = int(trace["actions"][time, episode])
                group = scores[k].reshape(scene.A, PER_ACTION)
                left = int(group[chosen].argmin()) + chosen * PER_ACTION
                other = group.clone()
                other[chosen] = torch.inf
                right = int(other.argmin())
                m = float(scores[k, right] - scores[k, left])
                if m > 0:
                    rows.append((int(time), int(episode), states[k], right // PER_ACTION,
                                 m, 0., left, right))
    rollin = scene.transitions
    if not rows:
        raise ValueError("No successful decision points")
    harm = scene.labels(net, base, rows)
    return rows, harm, n_success, rollin


def archive(scene, net, params, seed):
    rng = np.random.default_rng(seed)
    rows, harm, n_success, rollin = pool(scene, net, params, rng)
    v = flatten(params)
    grads = row_gradients(scene, net, params, v, rows)
    distances = np.array([r[4] for r in rows]) / np.maximum(np.linalg.norm(grads, axis=1), 1e-12)
    task_ids = np.asarray([scene.task_ids[r[1]] for r in rows])
    memory = {name: [] for name in METHODS}
    audit = []
    for j in scene.which:
        pool_ids = np.flatnonzero(task_ids == j)
        perm = rng.permutation(pool_ids)
        near = pool_ids[np.argsort(distances[pool_ids], kind="stable")]
        # Stable partition preserves the within-group random or distance ordering.
        orders = {"random": perm, "near": near,
                  "harm": perm[np.argsort(~harm[perm], kind="stable")],
                  "critical": near[np.argsort(~harm[near], kind="stable")]}
        audit.append(dict(task=int(j), points=len(pool_ids), harm=int(harm[pool_ids].sum())))
        for name in METHODS:
            memory[name].append(orders[name][:max(CAPS)])
    record = {}
    # A persistent slot stores two plans via one uint8 action ID per step,
    # a four-coordinate state, a scalar cue, goal, margin, time and label.
    slot_bytes = 4 * (4 + 1 + 2 + 1) + 2 * scene.H + 2
    for name, ids in memory.items():
        points = []
        for group in ids:
            for i in group:
                t, r, state, _, m, _, left, right = rows[i]
                bank = scene.bank[t, r, [left, right]].numpy()
                plans = (bank[:, :, None, :] == scene.spec.actions[None, None]).all(-1).argmax(-1)
                points.append(dict(task=int(task_ids[i]),time=t, state=state.astype(np.float32).tolist(),
                                   cue=float(scene.cue[r,0]),goal=scene.goal[r].tolist(),
                                   m=m, harm=bool(harm[i]), plans=plans.tolist()))
        record[name] = points
    return memory, grads, np.asarray([r[4] for r in rows]), harm, dict(
        n_success=n_success, n_pool=len(rows), per_task=audit,
        rollin_steps=rollin, label_steps=scene.transitions-rollin, slot_bytes=slot_bytes,
        selected={k: [int(harm[x[:8]].sum()) for x in ids] for k,ids in memory.items()},
        actual_slots={k:sum(min(8,len(x)) for x in ids) for k,ids in memory.items()},
        stored=record)


def evaluate(net, params, old, new, baseline):
    result = old.rollout(net, params)["success"]
    lost = baseline & ~result
    gained = ~baseline & result
    new_success = new.rollout(net, params)["success"]
    return dict(lost=int(lost.sum()),gained=int(gained.sum()), n_old=int(baseline.sum()),
                old_success=int(result.sum()), n=old.n, new_success=int(new_success.sum()),new_n=new.n,
                lost_per_task=[int(lost[old.task_ids==j].sum()) for j in old.which])


def solve_memory(d, m, g, n):
    """Keep the objective unchanged if the full-space solver misses its tolerance."""
    d = np.asarray(d, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    weights = np.ones(len(m))
    def solve(v, matrix):
        return correct(v, m, matrix, weights, n, .1, keep=.25, floor=.0001, tolerance=1e-7)
    try:
        x, cert = solve(d, g)
        return x, dict(cert, solver="full")
    except RuntimeError as err:
        if "duality gap" not in str(err):
            raise
    # The component of the update orthogonal to the gradient span is unchanged.
    q, _ = np.linalg.qr(g.T, mode="reduced")
    v = q.T @ d
    matrix = g @ q
    try:
        y, cert = solve(v, matrix)
        cert["solver"] = "qr"
    except RuntimeError as err:
        if "duality gap" not in str(err):
            raise
        lengths = np.linalg.norm(matrix,axis=1)
        use = lengths > 1e-12
        a = matrix[use] / lengths[use,None]
        b = .75*m[use] / lengths[use]
        cap = .1*lengths[use]/(n*.25*np.maximum(m[use],.0001))
        # The unconstrained solution is already within the ball because x=0
        # incurs no penalty. The ball therefore does not change the optimum.
        y, cert = signed_prox(v, a, b, cap)
        cert["solver"] = "qr_ball"
        if cert.get("rejected",False):
            raise RuntimeError(f"QR fallback failed: {cert}")
        cert["active"] = None
    return d + q @ (y-v), cert


def trial(family, seed, source, n):
    tasks = [PhysicalTask(family, i) for i in range(5)]
    future = [future_task(family, i) for i in range(5)]
    try:
        ckpt = source / "final_models.pt"
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        check = json.loads((source.parent.parent/"C12-R4-live-check"/source.name/"metrics.json").read_text())
        assert sha == check["checkpoint_sha256"]
        net = model_for(family)
        base = torch.load(ckpt, map_location="cpu", weights_only=True)["balanced_signed"]
        v = flatten(base)
        root = 310000013 * seed + (100003 if family == "point" else 0)
        dev = CountScene(tasks, range(5), 32, root+137)
        mem, grads, margins, harm, info = archive(dev, net, base, root+229)
        # The full memory is selected before creation of any update or test scene.
        held = Scene(tasks, range(5), n, root+701)
        baseline = held.rollout(net,base)["success"]
        assert baseline.any()
        records = []
        for j, task in enumerate(future):
            data = dataset(task, 24*BATCH, root+1009*j+2001)
            d = propose(net, params_at(v,base,True), data, None, root+29+j, False, 0, steps=24)
            fresh = Scene(future, [j], n, root+1009*j+3001)
            original = evaluate(net, params_at(v+d,base), held, fresh, baseline)
            hold = int(fresh.rollout(net,base)["success"].sum())
            slopes = grads @ d.numpy()
            update = dict(task=j, cue=task.cue, norm=float(d.norm()), raw=original, hold_new=hold,
                          methods={})
            for name, groups in mem.items():
                scores = {}
                for k in CAPS:
                    ids = np.concatenate([g[:k] for g in groups])
                    scores[str(k)] = int(np.sum(harm[ids] & (margins[ids] + slopes[ids] < 0)))
                ids = np.concatenate([g[:8] for g in groups])
                # The full budget of stored slots is used by every optimizer.
                x, cert = solve_memory(d.numpy(), margins[ids], grads[ids], info["n_success"])
                x = torch.as_tensor(x,dtype=d.dtype)
                assert x.norm() <= d.norm()+1e-5
                result = evaluate(net, params_at(v+x,base), held, fresh, baseline)
                update["methods"][name] = dict(**result, scores=scores, gap=cert["gap"],
                                               norm=float(x.norm()), active=cert["active"],
                                               solver=cert["solver"])
            records.append(update)
        ranking = {}
        actual = np.array([r["raw"]["lost"]for r in records])
        for name in METHODS:
            ranking[name] = {}
            for k in CAPS:
                s = np.array([r["methods"][name]["scores"][str(k)] for r in records])
                ranking[name][str(k)] = (float(spearmanr(s,actual).statistic)
                        if np.ptp(s) and np.ptp(actual) else None)
        return dict(seed=seed,family=family,checkpoint_sha256=sha,memory=info,
                    old_success=int(baseline.sum()),records=records,ranking=ranking)
    finally:
        for task in tasks+future:
            task.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family",choices=("cartpole","point"),required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--test",type=int,default=64)
    p.add_argument("--source",type=Path,default=Path("runs/C12-R4-signed"))
    p.add_argument("--runs",type=Path,default=Path("runs/C12-R5-memory"))
    args = p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        name = f"{args.family}-{seed}"
        result = run_record(args.runs/name,dict(family=args.family,seed=seed,
            test=args.test,dev=32,probe_steps=24,capacity=8,future_cues=CUES,
            future_goals=GOALS,methods=METHODS,threads=1),
            lambda:trial(args.family,seed,args.source/name,args.test), sources=SOURCES)
        print(name, round(result["seconds"],1),result["memory"]["selected"],
              {m:sum(r["methods"][m]["lost"] for r in result["records"]) for m in METHODS},flush=True)


if __name__ == "__main__":
    main()
