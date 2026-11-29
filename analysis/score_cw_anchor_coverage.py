"""Compare historical-anchor coverage and directional transfer on paired CW states."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from score_cw_directional_generalization import fit, interval, load, measure


def context(row):
    return row["observation"] + row["reference_mu"] + row["reference_log_std"]


def match_coverage(training, pairs):
    steps = training["time_features"][:, 0]
    scaler = StandardScaler().fit(training["state_features"][:, 2:])
    training_context = scaler.transform(training["state_features"][:, 2:])
    sides = ("reference", "updated")
    distances = {side: np.empty(len(pairs), dtype=float) for side in sides}
    covered = {side: np.empty(len(pairs), dtype=bool) for side in sides}
    thresholds = {}
    for step in sorted({entry[1] for entry in pairs}):
        history = np.flatnonzero(steps == step)
        examples = training_context[history]
        seeds = training["scenes"][history]
        norm = pairwise_distances(examples)
        norm[seeds[:, None] == seeds[None, :]] = np.inf
        cutoff = float(np.quantile(norm.min(axis=1), .95))
        if not np.isfinite(cutoff):
            raise ValueError(f"Insufficient independent historical states at step {step}")
        selected = [index for index, entry in enumerate(pairs) if entry[1] == step]
        for side in sides:
            query = scaler.transform([context(pairs[index][2][side]) for index in selected])
            distance = pairwise_distances(query, examples).min(axis=1)
            distances[side][selected] = distance
            covered[side][selected] = distance <= cutoff
        thresholds[str(step)] = cutoff
    return distances, covered, thresholds


def evaluate_labeled(train, pairs, side, horizon, covered):
    indices = [index for index, (_, _, pair) in enumerate(pairs) if pair[side]["reference_first"] is not None]
    if not indices:
        return dict(labeled_queries=0, coverage_subsets={})
    scenes = np.asarray([pairs[index][0] for index in indices])
    time_features = np.asarray([[pairs[index][1], pairs[index][2][side]["reference_first"]] for index in indices])
    rows = [pairs[index][2][side] for index in indices]
    state_features = np.column_stack((time_features, [context(row) for row in rows]))
    times = np.asarray([[horizon + 1 if value is None else value for value in row["perturbation_success_times"]]
                        for row in rows])
    amount = train["actions"][1, 0]
    gradients = (times[:, 1::2] - times[:, ::2]) / (2 * amount)
    time_estimate = fit(train["time_features"], train["gradients"], time_features)
    state_estimate = fit(train["state_features"], train["gradients"], state_features)
    base, out_base = measure(time_estimate, gradients, times, train["actions"])
    adapted, out_adapted = measure(state_estimate, gradients, times, train["actions"])
    benefit = out_base - out_adapted
    mask = covered[indices]
    subsets = {key: dict(states=int(which.sum()), state_over_time_steps=float(benefit[which].mean()),
                         paired_95=interval(benefit[which], scenes[which]))
               for key, which in (("covered", mask), ("outside", ~mask)) if which.any()}
    return dict(time_only=base, state=adapted, state_over_time_steps=float(benefit.mean()),
                paired_95=interval(benefit, scenes), coverage_subsets=subsets, labeled_queries=len(indices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    train = load(args.labels, args.features)
    encoded = args.queries.read_bytes()
    queries = json.loads(encoded)
    if train["source"] != queries["reference"]:
        raise ValueError("Historical and query risk labels must use the same reference policy")
    pairs = [(row["scene_seed"], int(step), pair) for row in queries["records"]
             for step, pair in row["decisions"].items()]
    scenes = np.asarray([scene for scene, _, _ in pairs])
    if np.intersect1d(scenes, train["scenes"]).size:
        raise ValueError("Historical and query scenes overlap")
    distances, covered, thresholds = match_coverage(train, pairs)
    coverage_difference = covered["updated"].astype(float) - covered["reference"]
    outcomes = {side: evaluate_labeled(train, pairs, side, queries["horizon"], covered[side])
                for side in ("reference", "updated")}
    result = dict(paired_states=len(pairs), paired_scenes=len(np.unique(scenes)),
                  historical_sha256=train["digest"], query_sha256=hashlib.sha256(encoded).hexdigest(),
                  thresholds_by_step=thresholds, covered={side: int(mask.sum()) for side, mask in covered.items()},
                  median_distances={side: float(np.median(values)) for side, values in distances.items()},
                  coverage_difference=float(coverage_difference.mean()),
                  coverage_difference_95=interval(coverage_difference, scenes), outcomes=outcomes)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
