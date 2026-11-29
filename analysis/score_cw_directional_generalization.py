"""Evaluate directional label transfer with whole scenarios held out."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(train_features, train_labels, test_features):
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    return model.fit(train_features, train_labels).predict(test_features)


def predictions(features, gradients, folds):
    estimate = np.empty_like(gradients)
    for train, held in folds:
        estimate[held] = fit(features[train], gradients[train], features[held])
    return estimate


def measure(estimate, gradients, times, actions):
    estimates = estimate @ actions.T
    tied_best = np.isclose(estimates, estimates.min(axis=1, keepdims=True), rtol=0, atol=1e-9)
    outcomes = (times * tied_best).sum(axis=1) / tied_best.sum(axis=1)
    norm = np.linalg.norm(estimate, axis=1) * np.linalg.norm(gradients, axis=1)
    cosine = np.divide(np.sum(estimate * gradients, axis=1), norm, out=np.zeros_like(norm), where=norm > 0)
    summary = dict(vector_rmse=float(np.sqrt(np.mean(np.square(estimate - gradients)))),
                   mean_direction_cosine=float(cosine[norm > 0].mean()) if np.any(norm > 0) else None,
                   defined_cosines=int(np.count_nonzero(norm)), expected_time=float(outcomes.mean()),
                   steps_saved_vs_uniform=float((times.mean(axis=1) - outcomes).mean()))
    return summary, outcomes


def interval(difference, scenes):
    rng = np.random.default_rng(20261226)
    unique, idx = np.unique(scenes, return_inverse=True)
    sample = rng.integers(len(unique), size=(2000, len(unique)))
    totals = np.bincount(idx, weights=difference)
    sizes = np.bincount(idx)
    means = totals[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    return np.quantile(means, (.025, .975)).tolist()


def load(label_path, feature_path):
    encoded = label_path.read_bytes()
    labels = json.loads(encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    rows = labels["trials"]
    with np.load(feature_path, allow_pickle=False) as data:
        if data["label_sha256"].item() != digest:
            raise ValueError("Features were reconstructed from a different set of labeled decisions")
        reconstructed_steps = int(data["environment_steps"].item())
        network_features = np.column_stack((data["observations"], data["means"], data["log_stds"]))
    horizon = labels["horizon"]
    times = np.asarray([[horizon + 1 if value is None else value for value in row["perturbation_success_times"]]
                        for row in rows])
    scenes = np.asarray([row["scene_seed"] for row in rows])
    time_features = np.asarray([[row["step"], row["reference_first"]] for row in rows])
    deltas = labels["deltas"]
    width = len(deltas) // 2
    amount = deltas[1][1]
    if deltas != [[index, signed * amount] for index in range(width) for signed in (-1, 1)]:
        raise ValueError("Unexpected direction ordering")
    actions = np.repeat(np.eye(width), 2, axis=0) * np.tile((-amount, amount), width)[:, None]
    gradients = (times[:, 1::2] - times[:, ::2]) / (2 * amount)
    return dict(source=labels["source"], digest=digest, steps=reconstructed_steps, times=times, scenes=scenes,
                time_features=time_features, state_features=np.column_stack((time_features, network_features)),
                actions=actions, gradients=gradients)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--test-labels", type=Path)
    parser.add_argument("--test-features", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or bool(args.test_labels) != bool(args.test_features):
        parser.error("choose a new output and supply both held-out files together")
    train = load(args.labels, args.features)
    test = load(args.test_labels, args.test_features) if args.test_labels else train
    if args.test_labels:
        if np.intersect1d(train["scenes"], test["scenes"]).size or not np.array_equal(train["actions"], test["actions"]):
            raise ValueError("The two sources must have disjoint scenes and the same actions")
        time_estimate, state_estimate = (fit(train[k], train["gradients"], test[k])
                                         for k in ("time_features", "state_features"))
    else:
        folds = tuple(GroupKFold(5).split(train["time_features"], train["gradients"], train["scenes"]))
        time_estimate, state_estimate = (predictions(train[k], train["gradients"], folds)
                                         for k in ("time_features", "state_features"))
    gradients, times, actions = (test[key] for key in ("gradients", "times", "actions"))
    time_result, time_outcome = measure(time_estimate, gradients, times, actions)
    state_result, state_outcome = measure(state_estimate, gradients, times, actions)
    improvement = time_outcome - state_outcome
    band = interval(improvement, test["scenes"])
    result = dict(source=test["source"], source_sha256=test["digest"], reconstructed_steps=test["steps"],
                  states=len(times), scenes=len(np.unique(test["scenes"])), time_only=time_result, state=state_result,
                  oracle_steps_saved_vs_uniform=float((times.mean(axis=1) - times.min(axis=1)).mean()),
                  steps_saved_vs_time_only=float(improvement.mean()), scene_interval_95=band,
                  passes_development_gate=bool(band[0] > 0))
    if args.test_labels:
        result.update(training_source=train["source"], training_label_sha256=train["digest"],
                      training_states=len(train["times"]))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
