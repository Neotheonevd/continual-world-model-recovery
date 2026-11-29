"""Measure the first-command identifiability and feasibility tradeoff exactly."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark_v1_exact_baselines import expert, stepping
from build_benchmark_v1 import state_plant, state_settings
from run import write_json


SCALES = {"cartpole": (.07, .04, .22, .35), "acrobot": (.15, .15, 2.5, 4.)}
NOISE = (.05, .20)
REPEATS = 6
RNG_SEED = 74133


def action_responses(task, models, starts, action_count):
    states = np.repeat(starts, action_count, axis=0)
    choices = np.tile(np.arange(action_count), len(starts))
    return np.stack([stepping(task, model, states.copy(), choices)[0].reshape(len(starts), action_count, -1)
                     for model in models], axis=1)


def continuation(task, models, true_index, states, initial, terminated, deadline, decide=None):
    q = states.copy()
    running = ~terminated
    success = terminated.copy() if task == "acrobot" else np.zeros(len(q), dtype=bool)
    for left in range(deadline - 1, 0, -1):
        live = np.flatnonzero(running)
        if not len(live):
            break
        if decide is None:
            command = np.empty(len(live), dtype=np.intp)
            for index, model in enumerate(models):
                use = initial[live] == index
                if use.any():
                    _, command[use] = expert(task, model, q[live[use]], left)
        else:
            command = decide(q[live], left, initial[live])
        q[live], stop = stepping(task, models[true_index], q[live], command)
        if task == "acrobot":
            success[live[stop]] = True
        running[live[stop]] = False
    return success if task == "acrobot" else running


def evaluate_pair(task, starts, models, masks, deadlines, learned=None):
    n, _, _, action_count = masks.shape
    neutral = action_count // 2
    sample = np.arange(n)
    counts = masks.sum(axis=1)
    if learned is None:
        response = action_responses(task, models, starts, action_count)
        predicted_counts, decide = counts[:, -1], None
    else:
        response, predicted_masks, decide = learned
        predicted_counts = predicted_masks.sum(axis=1)
    separation = ((response[:, 0] - response[:, 1]) / np.asarray(SCALES[task]))
    information = np.linalg.norm(separation, axis=-1)
    effort = np.abs(np.arange(action_count) - neutral)
    ordered = np.lexsort((np.arange(action_count), effort))
    report = {}
    for i, horizon in enumerate(deadlines):
        possible = masks[:, :, i].any(-1)
        both = possible.all(-1)
        disjoint = both & (counts[:, i].max(-1) < 2)
        report[str(horizon)] = {
            "scenes": n, "both_modes_feasible": int(both.sum()), "disjoint_first_actions": int(disjoint.sum()),
            "clairvoyant_first_choices": int(possible.sum()),
            "unlabeled_first_choices_upper_bound": int(counts[:, i].max(-1).sum()),
            "neutral_first_choices": int(counts[:, i, neutral].sum()),
            "mode_trials": 2 * n,
        }

    risk = predicted_counts == predicted_counts.max(-1, keepdims=True)
    actions = {
        "neutral": np.full(n, neutral),
        "information_only": ordered[information[:, ordered].argmax(-1)],
        "feasibility_only": ordered[risk[:, ordered].argmax(-1)],
        "feasibility_then_information": ordered[
            np.where(risk[:, ordered], information[:, ordered], -np.inf).argmax(-1)],
    }
    draws = np.random.default_rng(RNG_SEED).standard_normal((REPEATS, n, starts.shape[-1]))
    outcomes = {}
    for key, commands in actions.items():
        predicted = response[sample, :, commands] / np.asarray(SCALES[task])
        rows = []
        for true_index, env in enumerate(models):
            first, done = stepping(task, env, starts.copy(), commands)
            initial_viable = masks[sample, true_index, -1, commands]
            oracle = continuation(task, models, true_index, first, np.full(n, true_index), done, max(deadlines))
            if not np.array_equal(oracle, initial_viable):
                raise ValueError("Viability labels disagree with the re-executed oracle")
            records = {}
            for sigma in NOISE:
                seen = first[None] / np.asarray(SCALES[task]) + sigma * draws
                error = ((seen[:, :, None] - predicted[None]) ** 2).sum(-1)
                inferred = error.argmin(-1)
                success = [continuation(task, models, true_index, first, guessed, done, max(deadlines), decide)
                           for guessed in inferred]
                if (np.asarray(success) & ~initial_viable).any():
                    raise ValueError("A diagnosed impossible branch succeeded")
                records[str(sigma)] = {"identified": (inferred == true_index).astype(int).tolist(),
                                       "success": np.asarray(success, dtype=int).tolist()}
            rows.append({"first_viable": initial_viable.astype(int).tolist(), "conditions": records})
        outcomes[key] = {"commands": commands.tolist(), "modes": rows}
    return report, outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    manifest = args.data / "MANIFEST.json"
    content = json.loads(manifest.read_bytes())
    tasks = {}
    for task in SCALES:
        deadlines, settings = state_settings(task)
        entry = content["tasks"][task]["splits"]["validation"]
        source = args.data / entry["file"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Validation data hash mismatch")
        with np.load(source, allow_pickle=False) as data:
            starts, masks = data["start"], data["viable_first_action"]
        tasks[task] = {}
        for changed in ("reversal", "reversal_mass"):
            names = ("nominal", changed)
            indices = [tuple(settings).index(name) for name in names]
            envs = [state_plant(task, settings[name]) for name in names]
            try:
                bounds, rollouts = evaluate_pair(task, starts, envs, masks[:, indices], deadlines)
            finally:
                for env in envs:
                    env.close()
            tasks[task][changed] = {"bounds": bounds, "rollouts": rollouts, "validation_sha256": entry["sha256"]}
            print(task, changed, bounds[str(max(deadlines))], flush=True)
    write_json(args.output, {"split": "validation", "seed": RNG_SEED, "repeats": REPEATS, "noise": NOISE,
                             "tasks": tasks, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
