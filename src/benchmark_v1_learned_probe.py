"""Learn one-command probing and continuation on the frozen state benchmarks."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import acrobot_recovery
from benchmark_v1_exact_baselines import stepping
from benchmark_v1_probe_oracle import SCALES, action_responses, evaluate_pair
from build_benchmark_v1 import choices, state_plant, state_settings
from run import write_json


SEEDS = (74149, 74161, 74177)
OBS_SCALE = {"cartpole": (2.4, .21, 2., 3.), "acrobot": (np.pi, np.pi, 5., 9.)}


class ProbeModel(nn.Module):
    def __init__(self, task, actions, horizon, margin=False):
        super().__init__()
        self.actions = actions
        self.horizon = horizon
        self.margin = margin
        self.register_buffer("state_scale", torch.tensor(OBS_SCALE[task], dtype=torch.float32))
        self.register_buffer("response_scale", torch.tensor(SCALES[task], dtype=torch.float32))
        self.features = nn.Sequential(nn.Linear(7 if margin else 5, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU())
        self.mask = nn.Linear(96, 2 * actions)
        self.transition = nn.Linear(96, 8 * actions)

    def forward(self, states, remaining):
        scaled = states / self.state_scale
        if self.margin:
            phase = states[:, :2]
            scaled = torch.cat((phase.sin(), phase.cos(), scaled[:, 2:]), dim=-1)
        x = torch.cat((scaled, remaining[:, None] / self.horizon), dim=-1)
        features = self.features(x)
        return self.mask(features).reshape(-1, 2, self.actions), self.transition(features).reshape(-1, 2, self.actions, 4)

    @torch.no_grad()
    def evaluate(self, states, deadline):
        q = torch.as_tensor(states, dtype=torch.float32)
        masks, delta = self(q, q.new_full((len(q),), deadline))
        return (q[:, None, None] + delta * self.response_scale).numpy(), (masks >= 0).numpy()

    @torch.no_grad()
    def decide(self, states, left, modes):
        q = torch.as_tensor(states, dtype=torch.float32)
        masks, _ = self(q, q.new_full((len(q),), left))
        return masks[torch.arange(len(q)), modes].argmax(-1).numpy()


def train_data(task, models, starts, horizon, actions, margin=False):
    pools = [(starts, horizon)]
    sampler = np.random.default_rng(873712)
    controls = np.tile(np.arange(actions), len(starts))
    repeated = np.repeat(starts, actions, axis=0)
    for model in models:
        q, stop = stepping(task, model, repeated.copy(), controls)
        q = q[~stop]
        for left in range(horizon - 1, 0, -1):
            if not len(q):
                break
            pools.append((q, left))
            q, stop = stepping(task, model, q, sampler.integers(actions, size=len(q)))
            q = q[~stop]
    states, remaining, masks, residuals = [], [], [], []
    for q, left in pools:
        states.append(q)
        remaining.append(np.full(len(q), left))
        if margin:
            targets = [(acrobot_recovery.peaks(model, q, left) - 1).clip(-1, 1) for model in models]
        else:
            targets = [choices(task, model, q, left) for model in models]
        masks.append(np.stack(targets, axis=1))
        response = action_responses(task, models, q, actions)
        residuals.append((response - q[:, None, None]) / np.asarray(SCALES[task]))
    return tuple(torch.as_tensor(np.concatenate(parts), dtype=torch.float32)
                 for parts in (states, remaining, masks, residuals))


def fit(task, archive, first_count, actions, horizon, seed, margin=False):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 33211)
    model = ProbeModel(task, actions, horizon, margin)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(1600):
        rows = torch.cat((torch.randint(first_count, (64,), generator=generator),
                          torch.randint(first_count, len(archive[0]), (64,), generator=generator)))
        states, remaining, exact, responses = (value[rows] for value in archive)
        logits, errors = model(states, remaining)
        if margin:
            viability = F.smooth_l1_loss(logits, exact, beta=.05)
        else:
            viability = F.binary_cross_entropy_with_logits(logits, exact)
        loss = viability + F.smooth_l1_loss(errors, responses)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def compact(rollouts):
    result = {}
    for method, row in rollouts.items():
        outcomes = []
        for mode in row["modes"]:
            modes = {"physical_first_choices": sum(mode["first_viable"]), "conditions": {}}
            for noise, simulations in mode["conditions"].items():
                successful = np.sum(simulations["success"], axis=0)
                modes["conditions"][noise] = {"completed": int(successful.sum()),
                                              "identified": int(np.sum(simulations["identified"])),
                                              "successes_per_scene": successful.tolist()}
            outcomes.append(modes)
        result[method] = {"modes": outcomes, "commands": row["commands"]}
    return result


def read_split(data, entry):
    path = data / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("Frozen split hash mismatch")
    with np.load(path, allow_pickle=False) as raw:
        return raw["start"], raw["viable_first_action"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=tuple(SCALES), required=True)
    parser.add_argument("--acrobot-margin", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    if args.acrobot_margin and args.task != "acrobot":
        parser.error("the height margin is defined for Acrobot")
    torch.set_num_threads(2)
    manifest = (args.data / "MANIFEST.json").read_bytes()
    splits = json.loads(manifest)["tasks"][args.task]["splits"]
    train, _ = read_split(args.data, splits["train"])
    valid, exact = read_split(args.data, splits["validation"])
    deadlines, settings = state_settings(args.task)
    num_actions = exact.shape[-1]
    results = {}
    for changed in ("reversal", "reversal_mass"):
        names = ("nominal", changed)
        indices = [tuple(settings).index(name) for name in names]
        valid_labels = exact[:, indices]
        models = [state_plant(args.task, settings[name]) for name in names]
        try:
            archive = train_data(args.task, models, train, max(deadlines), num_actions, args.acrobot_margin)
            seeds = {}
            for seed in SEEDS:
                began = time.perf_counter()
                learner = fit(args.task, archive, len(train), num_actions, max(deadlines), seed, args.acrobot_margin)
                responses, predicted = learner.evaluate(valid, max(deadlines))
                bound, rollouts = evaluate_pair(args.task, valid, models, valid_labels, deadlines,
                                                (responses, predicted, learner.decide))
                true = valid_labels[:, :, -1]
                audit = {"true_positive": int((predicted & true).sum()), "false_positive": int((predicted & ~true).sum()),
                         "false_negative": int((~predicted & true).sum()), "true_negative": int((~predicted & ~true).sum())}
                seeds[seed] = dict(bounds=bound, decisions=audit, rollouts=compact(rollouts),
                                   seconds=time.perf_counter() - began)
                print(args.task, changed, seed, audit, flush=True)
        finally:
            for model in models:
                model.close()
        results[changed] = {"seed_results": seeds, "train_states": len(archive[0])}
    write_json(args.output, {"task": args.task, "evaluation": "validation", "seeds": SEEDS, "profiles": results,
                             "acrobot_margin": args.acrobot_margin,
                             "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "torch": torch.__version__})


if __name__ == "__main__":
    main()
