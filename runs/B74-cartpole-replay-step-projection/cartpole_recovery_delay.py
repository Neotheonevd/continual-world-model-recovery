"""Compare recovery-delay supervision with matched CartPole action-fork controls."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import cartpole_set_distillation as base
from recovery_projection import correct_step, project_conditional_risk, project_risk
from run import write_json


SCORES = ("distill", "immediate", "terminal", "death_time", "recovery_time")
SOURCES = ("cartpole_recovery_delay.py", "recovery_projection.py", "cartpole_set_distillation.py", "audit_reachability.py",
           "audit_recovery.py", "cartpole.py", "visual_data.py", "visual_pilot.py",
           "visual_continual.py", "balance.py", "continual.py", "protection.py", "propagation.py", "run.py")


@torch.no_grad()
def actions(actor, states, left, device):
    return actor(torch.as_tensor(base.inputs(states, left), dtype=torch.float32, device=device)).argmax(-1).cpu().numpy()


def fork_costs(env, states, left, continuation, device):
    n, k = len(states), len(base.FORCES)
    initial_actions = np.tile(np.arange(k), n)
    states = np.repeat(states, k, axis=0)
    alive = np.ones(len(states), dtype=bool)
    first_loss = np.zeros(len(states))
    death = np.zeros(len(states))
    for elapsed in range(1, left+1):
        rows = np.flatnonzero(alive)
        if not len(rows):
            break
        action = initial_actions[rows] if elapsed == 1 else actions(continuation, states[rows], left-elapsed+1, device)
        next_state = base.reach.advance(env, states[rows], base.FORCES[action])
        dead = base.vd.failed("cartpole", next_state)
        viable = ~dead
        if elapsed < left and viable.any():
            viable[viable] = base.bounds(env, next_state[viable], left-elapsed)[0].any(-1)
        just_lost = ~viable & (first_loss[rows] == 0)
        first_loss[rows[just_lost]] = (left-elapsed+1)/base.HORIZON
        death[rows[dead]] = (left-elapsed+1)/base.HORIZON
        states[rows] = next_state
        alive[rows[dead]] = False
    if not np.array_equal(first_loss == 0, alive):
        raise RuntimeError("Exact viability and surviving fork disagree")
    return np.stack((~alive, death, first_loss), axis=1).reshape(n, k, 3)


def collect(env, rollin, continuation, args, seed, *, full=False):
    proposed = base.cartpole.initial(5400, np.random.default_rng(seed))
    possible = base.bounds(env, proposed, base.HORIZON)[0]
    mixed = (possible.sum(-1) > 1) & (~possible).any(-1)
    chosen = np.r_[np.flatnonzero(mixed)[:args.memory//2], np.flatnonzero(possible.all(-1))[:args.memory//2]]
    if len(chosen) != args.memory:
        raise RuntimeError("Not enough development starts")
    states = proposed[chosen]
    viable = possible[chosen]
    inputs, scores = [], []
    for left in range(base.HORIZON, 0, -1):
        if not len(states):
            break
        forks = fork_costs(env, states, left, continuation, args.device)
        inputs.append(base.inputs(states, left))
        scores.append(np.concatenate((~viable[:, :, None], forks), axis=-1))
        selected = actions(rollin, states, left, args.device)
        states = base.reach.advance(env, states, base.FORCES[selected])
        if left > 1:
            viable = base.bounds(env, states, left-1)[0]
            keep = viable.any(-1) & ~base.vd.failed("cartpole", states)
            states, viable = states[keep], viable[keep]

    inputs, scores = np.concatenate(inputs), np.concatenate(scores)
    with torch.no_grad():
        x = torch.as_tensor(inputs, dtype=torch.float32, device=args.device)
        selected = continuation(x).argmax(-1).cpu().numpy()
    chosen_scores = scores[np.arange(len(scores)), selected]
    timing = chosen_scores[:, None, -1] > scores[:, :, -1]
    timing_terminal_tie = timing & (chosen_scores[:, None, 1] == scores[:, :, 1])
    timing_immediate_tie = timing & (chosen_scores[:, None, 0] == scores[:, :, 0])
    timing_death_tie = timing & (chosen_scores[:, None, 2] == scores[:, :, 2])
    oracle = np.maximum(chosen_scores[:, -1] - scores[:, :, -1].min(-1), 0)
    report = {"fork_states": len(x), "simulated_first_actions": len(x)*len(base.FORCES),
              "any_strict_recovery_improvement": int(timing.any(-1).sum()),
              "terminal_tie": int(timing_terminal_tie.any(-1).sum()),
              "immediate_tie": int(timing_immediate_tie.any(-1).sum()),
              "death_time_tie": int(timing_death_tie.any(-1).sum()), "mean_oracle_improvement": float(oracle.mean())}
    order = np.arange(len(x)) if full else np.random.default_rng(seed+129).permutation(len(x))[:args.memory]
    return (x[order], torch.as_tensor(scores[order], dtype=torch.float32, device=args.device),
            torch.as_tensor(selected[order], device=args.device)), report


def repair(actor, fresh, mem, reference, args, seed, method):
    generator = torch.Generator(device=args.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=.001)
    replay_projection = method.startswith("step_") and method.endswith("_replay")
    step_method = method.removesuffix("_replay")
    step_projection = step_method in ("step_recovery", "step_recovery_joint", "step_terminal_joint")
    parameters = tuple(actor.parameters())
    if step_projection:
        step_stats = torch.zeros(3, device=args.device)
    for _ in range(args.updates-args.preview):
        picks = torch.randint(len(fresh[0]), (48,), device=args.device, generator=generator)
        sample = torch.randint(len(mem[0]), (48,), device=args.device, generator=generator)
        loss = F.cross_entropy(actor(fresh[0][picks]), fresh[1][picks])
        logits = actor(mem[0][sample])
        if step_projection:
            column = 1 if step_method == "step_terminal_joint" else 3
            risk = (logits.softmax(-1) * mem[1][sample, :, column]).sum(-1).mean()
            risk_grad = torch.nn.utils.parameters_to_vector(
                torch.autograd.grad(risk, parameters, retain_graph=replay_projection))
            previous = torch.nn.utils.parameters_to_vector(parameters).detach()
            if replay_projection:
                fresh_grad = torch.nn.utils.parameters_to_vector(
                    torch.autograd.grad(loss, parameters, retain_graph=True))
                with torch.no_grad():
                    costs = mem[1][sample, :, 1]
                    probabilities = (reference(mem[0][sample]) - args.tilt * costs).softmax(-1)
                loss = loss + args.weight * F.kl_div(logits.log_softmax(-1), probabilities, reduction="batchmean")
        elif method in ("terminal_projection", "recovery_projection", "conditional_projection"):
            with torch.no_grad():
                old_logits = reference(mem[0][sample])
                if method == "conditional_projection":
                    costs = mem[1][sample]
                    target = project_conditional_risk(logits, old_logits, costs[:, :, 1].bool(), costs[:, :, 3])
                else:
                    column = 1 if method == "terminal_projection" else 3
                    target = project_risk(logits, old_logits.softmax(-1), mem[1][sample, :, column])
            loss = loss + args.weight * F.kl_div(logits.log_softmax(-1), target, reduction="batchmean")
        elif method == "distill" or method.endswith("_tilt"):
            with torch.no_grad():
                teacher = reference(mem[0][sample])
                if method == "conditional_recovery_tilt":
                    costs = mem[1][sample]
                    failure = costs[:,:,1].bool()
                    terminal_logits = teacher-args.tilt*failure
                    has_failures = failure.any(1,keepdim=True)
                    failed_logits = terminal_logits.masked_fill(has_failures & ~failure,-torch.inf)
                    time_logits = failed_logits-args.tilt*costs[:,:,3]
                    scale = failed_logits.logsumexp(1,keepdim=True)-time_logits.logsumexp(1,keepdim=True)
                    teacher = torch.where(failure,time_logits+scale,terminal_logits)
                    expected = (terminal_logits.softmax(-1)*failure).sum(1)
                    actual = (teacher.softmax(-1)*failure).sum(1)
                    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
                elif method.endswith("_tilt"):
                    objective = method.removesuffix("_tilt")
                    costs = mem[1][sample, :, SCORES.index(objective)-1]
                    teacher = teacher - args.tilt*(costs-costs.min(-1,keepdim=True).values)
                probabilities = teacher.softmax(-1)
            loss = loss + args.weight*F.kl_div(logits.log_softmax(-1), probabilities, reduction="batchmean")
        elif method in SCORES[1:]:
            index = SCORES.index(method)-1
            scores = mem[1][sample, :, index]
            preview_action = mem[2][sample, None]
            chosen_score = scores.gather(-1, preview_action)
            gap = (chosen_score - scores).clamp_min(0)
            margins = (args.margin + logits.gather(-1, preview_action) - logits).relu()
            loss = loss + args.weight*(gap*margins).sum()/gap.gt(0).sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step_projection:
            with torch.no_grad():
                step = torch.nn.utils.parameters_to_vector(parameters) - previous
                if not replay_projection:
                    fresh_grad = None
                    if step_method.endswith("_joint"):
                        fresh_grad = torch.nn.utils.parameters_to_vector([p.grad for p in parameters])
                corrected = correct_step(step, risk_grad, .25, fresh_grad)
                step_stats.add_(torch.stack((
                    (torch.dot(step, risk_grad) > 0).float(),
                    (corrected != step).any().float(),
                    (torch.dot(corrected, risk_grad) > 1e-8).float(),
                )))
                for p, updated in zip(parameters, (previous + corrected).split([p.numel() for p in parameters])):
                    p.copy_(updated.reshape_as(p))
    if step_projection:
        return dict(zip(("risky_proposals", "corrected", "residual_increases"), step_stats.int().tolist()))


def matched_rollin_controls(preview, reference):
    """Give every loss the same records within each roll-in distribution."""
    slots = len(preview[0])
    combined = tuple(torch.cat((a,b)) for a,b in zip(preview,reference,strict=True))
    _, first = np.unique(combined[0].cpu().numpy(),axis=0,return_index=True)
    unique = np.sort(first)
    preview_rows = unique[unique<slots]
    reference_rows = unique[unique>=slots]
    balanced = np.r_[preview_rows[:slots//2],reference_rows[:slots//2]]
    chosen = np.r_[balanced,unique[~np.isin(unique,balanced)][:slots-len(balanced)]]
    if len(chosen)!=slots:
        raise RuntimeError("Too few distinct examples for matched mixed roll-in")
    return {"preview":preview,"reference":reference,"mixed":tuple(x[chosen] for x in combined)}


@torch.no_grad()
def allocation_controls(pool,reference,preview,args,seed):
    obs,costs,selected = pool
    terminal = costs[:,:,1]
    timing = costs[:,:,3]
    initial = selected[:,None]
    terminal_gain = terminal.gather(1,initial).squeeze(1)-terminal.min(1).values
    timing_gain = (timing.gather(1,initial)-timing).clamp_min(0)
    same_outcome = terminal.gather(1,initial)==terminal
    timing_gain = (timing_gain*same_outcome).max(1).values
    prior = reference(obs).softmax(-1)
    discrepancy = F.kl_div(preview(obs).log_softmax(-1),prior,reduction="none").sum(-1)
    order = torch.as_tensor(np.random.default_rng(seed).permutation(len(obs)),device=obs.device)
    buffers = {"uniform":order[:args.memory]}
    for name,score in (("prediction",discrepancy),("terminal",terminal_gain),("timing",timing_gain)):
        front = order[score[order].argsort(descending=True,stable=True)[:args.memory//2]]
        buffers[name] = torch.cat((front,order[~torch.isin(order,front)][:args.memory-len(front)]))
    info = {}
    methods = [("ft","ft",pool),("uniform_distill","distill",tuple(x[buffers["uniform"]] for x in pool))]
    for name,ids in buffers.items():
        values = tuple(x[ids] for x in pool)
        info[name] = {"contained_timing_gain":int((timing_gain[ids]>0).sum()),
                      "contained_terminal_gain":int((terminal_gain[ids]>0).sum()),"memory":len(ids)}
        methods.extend((f"{name}_{objective}",objective,values) for objective in ("terminal_tilt","recovery_time_tilt"))
    return methods,info


def trial(args, seed):
    env = base.cartpole.create(0.)
    try:
        integration_error = base.verify(env, seed)
        old = base.examples(env, args.examples, seed+137, args.device, False)
        fresh = base.examples(env, args.examples, seed+731, args.device, True)
        torch.manual_seed(seed)
        reference = nn.Sequential(nn.Linear(5,64), nn.Tanh(), nn.Linear(64,64), nn.Tanh(),
                                  nn.Linear(64,len(base.FORCES))).to(args.device)
        base.update(reference, old, args, seed+671, "ft", steps=args.warmup)
        preview = deepcopy(reference)
        base.update(preview, fresh, args, seed+593, "ft", steps=args.preview)
        on_policy, on_audit = collect(env, preview, preview, args, seed+41141, full=args.allocation_study)
        reference_policy, ref_audit = collect(env, reference, preview, args, seed+41141)
        proposals = base.cartpole.initial(11000, np.random.default_rng(seed+201611))
        counts = base.bounds(env, proposals, base.HORIZON)[0].sum(-1)
        frontier = proposals[(counts>1) & (counts<len(base.FORCES))][:args.frontier_trials]
        if len(frontier) != args.frontier_trials:
            raise RuntimeError("Insufficient held-out mixed-action starts")
        natural = base.cartpole.initial(args.trials, np.random.default_rng(seed+137701))
        fits = {"frozen": reference, "preview": preview}
        allocations = {}
        if not args.audit_only:
            controls = ("ft", "distill", *(f"{m}_tilt" for m in SCORES[1:])) if args.tilt else ("ft", *SCORES)
            if args.allocation_study:
                methods,allocations = allocation_controls(on_policy,reference,preview,args,seed+7101)
            elif args.rollin_study:
                methods = [("ft","ft",on_policy)]
                for rollin,data in matched_rollin_controls(on_policy,reference_policy).items():
                    methods.extend((f"{rollin}_{m}",m,data) for m in ("distill","terminal_tilt","recovery_time_tilt"))
            else:
                methods = [(m, m, on_policy) for m in controls]
                methods.append(("reference_rollin", "recovery_time_tilt" if args.tilt else "recovery_time", reference_policy))
            for name, objective, data in methods:
                actor = deepcopy(preview)
                repair(actor, fresh, data, reference, args, seed+1163, objective)
                fits[name] = actor
        return {"natural": {m: base.evaluate(actor, env, natural, args.device) for m, actor in fits.items()},
                "frontier": {m: base.evaluate(actor, env, frontier, args.device) for m, actor in fits.items()},
                "coverage": {"preview": on_audit, "reference": ref_audit, "allocations":allocations}, "integration_error": integration_error}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=(3299, 3301, 3307))
    parser.add_argument("--examples", type=int, default=1800)
    parser.add_argument("--warmup", type=int, default=700)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--preview", type=int, default=250)
    parser.add_argument("--memory", type=int, default=256)
    parser.add_argument("--trials", type=int, default=280)
    parser.add_argument("--frontier-trials", type=int, default=128)
    parser.add_argument("--weight", type=float, default=1.)
    parser.add_argument("--margin", type=float, default=.6)
    parser.add_argument("--tilt", type=float, default=0.)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--rollin-study", action="store_true")
    parser.add_argument("--allocation-study", action="store_true")
    args = parser.parse_args()
    if not 0 < args.preview < args.updates or args.memory<2 or args.memory%2:
        parser.error("Preview must be within the update budget and memory must be positive and even")
    if not math.isfinite(args.tilt) or args.tilt<0:
        parser.error("The distribution tilt must be finite and nonnegative")
    if (args.rollin_study or args.allocation_study) and not args.tilt:
        parser.error("The matched studies require a positive teacher tilt")
    if args.rollin_study and args.allocation_study:
        parser.error("Choose one matched study per run")
    torch.set_num_threads(2)
    root = Path("runs")/args.name
    root.mkdir(parents=True, exist_ok=False)
    sources = {}
    for name in SOURCES:
        raw = Path(__file__).with_name(name).read_bytes()
        (root/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    plan = "recovery_delay_rollin" if args.rollin_study else ("recovery_delay_distillation" if args.tilt else "cartpole_recovery_delay")
    if args.allocation_study:
        plan = "recovery_timing_allocation"
    (root/"plan.md").write_bytes(Path(f"configs/{plan}.md").read_bytes())
    for seed in args.seeds:
        part = root/str(seed)
        part.mkdir()
        write_json(part/"config.json", {**vars(args), "seed":seed, "deadline":base.HORIZON, "forces":base.FORCES.tolist()})
        metadata = {"sources":sources, "status":"running", "started":datetime.now(timezone.utc).isoformat(),
                    "command":sys.argv, "torch":torch.__version__, "hardware":args.device}
        write_json(part/"metadata.json", metadata)
        start = time.perf_counter()
        try:
            result = trial(args, seed)
            write_json(part/"metrics.json", {**result, "seconds":time.perf_counter()-start})
            metadata["status"] = "ok"
            print(seed, result["coverage"], {m:sum(v["success"]) for m,v in result["frontier"].items()}, flush=True)
        except Exception as error:
            metadata.update(status="error", error=repr(error))
            raise
        finally:
            metadata["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(part/"metadata.json", metadata)


if __name__ == "__main__":
    main()
