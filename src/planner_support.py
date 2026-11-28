"""Compare policy-aligned support against random queries without old outcome labels."""

from pathlib import Path

import torch

from adaptation import CONFIG as ADAPTATION_CONFIG, arguments, mpc, run_matrix
from propagation import costs, rollout


CONFIG = {**ADAPTATION_CONFIG, "seeds": [167, 173, 179, 181, 191, 193, 197, 199]}


@torch.no_grad()
def build(net, params, support, seed):
    states, random_actions, cue, goals = support
    initial = states[:, 0, 0]
    n, k, horizon, _ = random_actions.shape
    generator = torch.Generator().manual_seed(seed)
    count = CONFIG["mpc_candidates"]
    mean = torch.zeros((n, 1, horizon, 2), device=states.device)
    sd = torch.full_like(mean, 0.68)
    all_actions = []
    all_costs = []
    for _ in range(CONFIG["mpc_iterations"]):
        noise = torch.randn((n, count, horizon, 2), generator=generator).to(states.device)
        actions = (mean + sd * noise).clamp(-1, 1)
        endpoint = rollout(net, params, initial[:, None].expand(-1, count, -1), actions,
                           cue[:, :1].expand(-1, count, -1))
        loss = costs(endpoint, goals)
        all_actions.append(actions)
        all_costs.append(loss)
        elite = loss.topk(6, largest=False).indices
        elite = actions.gather(1, elite[..., None, None].expand(-1, -1, horizon, 2))
        mean, sd = elite.mean(dim=1, keepdim=True), elite.std(dim=1, keepdim=True).clamp_min(0.12)
    paths, loss = torch.cat(all_actions, dim=1), torch.cat(all_costs, dim=1)
    available = torch.ones_like(loss, dtype=torch.bool)
    distances = torch.full_like(loss, torch.inf)
    chosen_paths = []
    for _ in range(k):
        distinct = available & (distances >= 0.35)
        best = loss.masked_fill(~distinct, torch.inf).argmin(-1)
        backup = distances.masked_fill(~available, -torch.inf).argmax(-1)
        selected = torch.where(distinct.any(-1), best, backup)
        available.scatter_(1, selected[:, None], False)
        path = paths.gather(1, selected[:, None, None, None].expand(-1, 1, horizon, 2))
        chosen_paths.append(path)
        gap = (paths[:, :, 0] - path[:, :, 0]).square().sum(-1).sqrt()
        distances = torch.minimum(distances, gap)
    # Only the start is observed. Future entries are not used by the label-free guard.
    study_states = torch.zeros_like(states)
    study_states[:, :, 0] = initial[:, None]
    return study_states, torch.cat(chosen_paths, dim=1), cue, goals


if __name__ == "__main__":
    run_matrix("C05-planner-support", CONFIG, "configs/planner_support.md", arguments(),
               files_extra=(Path(__file__).name,), policy_support=build, mpc=mpc)
