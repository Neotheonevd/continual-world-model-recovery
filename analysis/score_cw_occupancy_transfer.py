"""Test equal-sized directional label pools from paired policy visits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from score_cw_anchor_coverage import context
from score_cw_directional_generalization import fit, interval, measure


SIDES = ("reference", "updated")
REGIMES = ("reference", "mixed", "updated")


def prepare(pairs, side, horizon, actions, use_first):
    entries = [i for i, (_, _, pair) in enumerate(pairs) if pair[side]["reference_first"] is not None]
    features, times = [], []
    for index in entries:
        _, step, pair = pairs[index]
        row = pair[side]
        timing = [step, row["reference_first"]] if use_first else [step]
        features.append(timing + context(row))
        times.append([horizon + 1 if hit is None else hit for hit in row["perturbation_success_times"]])
    times = np.asarray(times)
    if times.shape != (len(entries), len(actions)):
        raise ValueError("Each successful reference must have every signed intervention")
    gradients = (times[:, 1::2] - times[:, ::2]) / (2 * actions[1, 0])
    return dict(features=np.asarray(features), times=times, gradients=gradients,
                entries=np.asarray(entries), position={value: i for i, value in enumerate(entries)})


def compare(pairs, horizon, actions, use_first):
    scenes = np.asarray([scene for scene, _, _ in pairs])
    datasets = {side: prepare(pairs, side, horizon, actions, use_first) for side in SIDES}
    common = np.intersect1d(*(datasets[side]["entries"] for side in SIDES))
    regimes = {side: {name: np.full_like(data["gradients"], np.nan) for name in REGIMES}
               for side, data in datasets.items()}
    rng = np.random.default_rng(20261254)
    fit_records = []
    for build, test in GroupKFold(5).split(scenes, groups=scenes):
        selected = np.intersect1d(build, common)
        if len(selected) < 2:
            raise ValueError("An insufficient number of paired visits have successful labels in both")
        replacement = rng.permutation(len(selected))[:len(selected) // 2]
        paired = {side: [data["position"][value] for value in selected] for side, data in datasets.items()}
        fit_records.append(dict(paired_states=len(selected), updated_in_mixed=len(replacement),
                                held_scenes=len(np.unique(scenes[test]))))
        for name in REGIMES:
            source = "reference" if name == "mixed" else name
            x = datasets[source]["features"][paired[source]].copy()
            y = datasets[source]["gradients"][paired[source]].copy()
            if name == "mixed":
                other = np.asarray(paired["updated"])[replacement]
                x[replacement] = datasets["updated"]["features"][other]
                y[replacement] = datasets["updated"]["gradients"][other]
            for side, data in datasets.items():
                eligible = np.isin(data["entries"], test)
                regimes[side][name][eligible] = fit(x, y, data["features"][eligible])
    comparisons = {}
    for side, data in datasets.items():
        predicted = regimes[side]
        if any(not np.isfinite(values).all() for values in predicted.values()):
            raise ValueError("Every eligible query must have a finite held-out prediction")
        results = {name: measure(values, data["gradients"], data["times"], actions)
                   for name, values in predicted.items()}
        tests = {}
        for name in ("mixed", "updated"):
            gain = results["reference"][1] - results[name][1]
            tests[name] = dict(steps_saved=float(gain.mean()), paired_95=interval(gain, scenes[data["entries"]]))
        comparisons[side] = dict(states=len(data["entries"]), scenes=len(np.unique(scenes[data["entries"]])),
                                 outcomes={name: result for name, (result, _) in results.items()},
                                 versus_reference=tests)
    return dict(common_label_states=len(common), common_label_scenes=len(np.unique(scenes[common])),
                folds=fit_records, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    encoded = args.queries.read_bytes()
    queries = json.loads(encoded)
    pairs = [(row["scene_seed"], int(step), pair) for row in queries["records"]
             for step, pair in row["decisions"].items()]
    width = len(pairs[0][2]["reference"]["reference_mu"])
    amount = queries.get("coordinate_offset", 0.8)
    actions = np.repeat(np.eye(width), 2, axis=0) * np.tile((-amount, amount), width)[:, None]
    main_result = compare(pairs, queries["horizon"], actions, use_first=False)
    check = main_result["comparisons"]["updated"]["versus_reference"]["mixed"]
    result = dict(task=queries["task"], query_sha256=hashlib.sha256(encoded).hexdigest(), primary=main_result,
                  observed_reference_finish=compare(pairs, queries["horizon"], actions, use_first=True),
                  independent_evaluation_gate=check["paired_95"][0] > 0)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: v["versus_reference"] for name, v in main_result["comparisons"].items()}, indent=2))


if __name__ == "__main__":
    main()
