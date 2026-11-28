"""Protect the elite-set boundaries of an adaptive planner."""

from functools import partial
from pathlib import Path

import torch
from torch.func import jacrev

from adaptation import CONFIG as ADAPTATION_CONFIG, arguments, mpc, run_matrix
from propagation import rollout
from protection import flatten, project, unpack


SEEDS = [211, 223, 227, 229]
ELITES = 6


def starts(data, limit=None):
    s, _, c, g = data
    if limit and len(s) > limit:
        take = torch.linspace(0, len(s) - 1, limit, device=s.device).round().long()
        s, c, g = s[take], c[take], g[take]
    return s[:, 0, 0], c[:, 0], g


def score(net, params, inputs, actions, cost_fn):
    x, c, g = inputs
    count = actions.shape[1]
    prediction = rollout(net, params, x[:, None].expand(-1, count, -1),
                         actions, c[:, None].expand(-1, count, -1))
    return cost_fn(prediction, g)


@torch.no_grad()
def trace(net, params, inputs, seed, cfg, cost_fn):
    x, _, _ = inputs
    horizon = cfg["mpc_horizon"]
    samples = cfg["mpc_candidates"]
    rng = torch.Generator().manual_seed(seed)
    mean = x.new_zeros((len(x), 1, horizon, 2))
    sd = torch.full_like(mean, 0.68)
    history = []
    for _ in range(cfg["mpc_iterations"]):
        noise = torch.randn((len(x), samples, horizon, 2), generator=rng).to(x.device)
        actions = (mean + sd * noise).clamp(-1, 1)
        costs = score(net, params, inputs, actions, cost_fn)
        ranked = costs.topk(ELITES, largest=False).indices
        elite_ids = ranked.sort(dim=1).values
        elite_actions = actions.gather(1, elite_ids[:, :, None, None].expand(-1, -1, horizon, 2))
        mean = elite_actions.mean(dim=1, keepdim=True)
        sd = elite_actions.std(dim=1, keepdim=True).clamp_min(0.12)
        history.append((actions, costs, elite_ids, ranked[:, 0]))
    return history


def compare_pairs(actions, before, after, keep):
    n, k = before.shape
    member = torch.zeros_like(before, dtype=torch.bool).scatter_(1, keep, True)
    lower = before.gather(1, keep)
    margins = before[:, None, :] - lower[:, :, None]
    changes = after - before
    relative_change = changes[:, None, :] - changes.gather(1, keep)[:, :, None]
    allowed = (~member[:, None, :]) & (margins > 1e-6)
    risk = (-relative_change / margins.clamp_min(1e-6)).masked_fill(~allowed, -torch.inf)
    value, pair = risk.flatten(1).max(dim=1)
    winner = keep.gather(1, (pair // k)[:, None]).squeeze(1)
    challenger = pair % k
    rows = torch.arange(n, device=actions.device)
    return value, margins[rows, pair // k, challenger], actions[rows, winner], actions[rows, challenger]


def apply_constraint(net, params, delta, inputs, candidates, adaptation, cfg, cost_fn):
    base = flatten(params).detach()
    risk, gaps, best, others = (torch.stack(items, dim=1) for items in zip(*candidates))
    values, round_ids = risk.max(dim=1)
    count = min(cfg["guard_count"], int(torch.isfinite(values).sum()))
    if not count:
        return delta, 0.0
    selected = values.topk(count).indices
    rounds = round_ids[selected]
    pair_actions = torch.stack((best[selected, rounds], others[selected, rounds]), dim=1)
    chosen_inputs = tuple(x[selected] for x in inputs)

    def gap(vector):
        pairs = score(net, unpack(vector, params), chosen_inputs, pair_actions, cost_fn)
        return pairs[:, 1] - pairs[:, 0]

    rows = jacrev(gap)(base)
    floor = -(1.0 - cfg["reserve"]) * gaps[selected, rounds]
    if adaptation is not None:
        row, lower = adaptation
        rows = torch.cat((rows, row[None]))
        floor = torch.cat((floor, lower[None]))
    return project(delta, rows, floor)


def protect(net, params, delta, support, test, adaptation, cfg, cost_fn, seed):
    reference = starts(support)
    heldout = starts(test, limit=320)
    held_seed = seed + 457
    with torch.no_grad():
        candidates = []
        proposed = unpack(flatten(params).detach() + delta, params)
        old_trace = trace(net, params, reference, seed, cfg, cost_fn)
        for idx, (actions, old, elite, winner) in enumerate(old_trace):
            after = score(net, proposed, reference, actions, cost_fn)
            keep = elite if idx + 1 < len(old_trace) else winner[:, None]
            candidates.append(compare_pairs(actions, old, after, keep))
        held_trace = trace(net, params, heldout, held_seed, cfg, cost_fn)
    updates = {
        "final_only": apply_constraint(net, params, delta, reference, candidates[-1:],
                                       adaptation, cfg, cost_fn),
        "search_trace": apply_constraint(net, params, delta, reference, candidates,
                                         adaptation, cfg, cost_fn),
    }

    @torch.no_grad()
    def evaluate(updated):
        actual = trace(net, updated, heldout, held_seed, cfg, cost_fn)
        early_same = (actual[0][2] == held_trace[0][2]).all(-1)
        old_paths, _, _, old_ids = held_trace[-1]
        fixed_pred = score(net, updated, heldout, old_paths, cost_fn)
        now_paths, _, _, now_ids = actual[-1]
        batch = torch.arange(len(old_ids), device=old_ids.device)
        control_same = (now_paths[batch, now_ids, 0] - old_paths[batch, old_ids, 0]).abs().amax(-1) < 1e-6
        return {"elite_same": early_same.float().mean().item(),
                "fixed_final_same": (fixed_pred.argmin(-1) == old_ids).float().mean().item(),
                "action_same": control_same.float().mean().item()}

    return updates, evaluate


if __name__ == "__main__":
    import reacher

    args = arguments()
    paths = (Path(__file__).name, "reacher.py")
    config = {**ADAPTATION_CONFIG, "seeds": SEEDS}
    run_matrix("C06-search-trace-synthetic", config, "configs/search_trace.md", args,
               files_extra=paths, adaptive_guard=protect, mpc=mpc)
    config = {**reacher.CONFIG, "seeds": SEEDS}
    reacher.verify_nominal()
    run_matrix("C06-search-trace-reacher", config, "configs/search_trace.md", args,
               files_extra=paths, adaptive_guard=protect, source=reacher.sample,
               task_cost=reacher.cost, mpc=reacher.mpc)
