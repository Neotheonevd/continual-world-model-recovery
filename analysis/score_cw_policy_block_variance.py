"""Separate recorded mean and exploration effects and test a curvature proxy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from score_cw_directional_generalization import interval
from score_cw_policy_block_audit import evaluate, truncated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    encoded = args.raw.read_bytes()
    original = json.loads(encoded)
    mixed = json.loads(args.mixed.read_bytes())
    if hashlib.sha256(encoded).hexdigest() != mixed["audit_sha256"]:
        raise ValueError("The two files must be from the same simulator audit")
    base, extra = original["records"], mixed["records"]
    key = lambda row: (row["scene_seed"], row["step"])
    if [key(row) for row in base] != [key(row) for row in extra]:
        raise ValueError("The policy blocks must be paired at the same ordered states")

    horizon = original["horizon"]
    prior = np.asarray([[truncated(pair, horizon) for pair in row["paired_first_success"]] for row in base])
    intermediate = np.asarray([truncated(row["mixed_first_success"], horizon) for row in extra])
    scenes = np.asarray([row["scene_seed"] for row in base])
    by_component = dict(mean=intermediate - prior[:, :, 0], exploration=prior[:, :, 1] - intermediate)
    effects = {}
    for name, change in by_component.items():
        avg = change.mean(axis=1)
        effects[name] = dict(mean_steps=float(avg.mean()), paired_95=interval(avg, scenes),
                             harmful=int(np.count_nonzero(change > 0)), beneficial=int(np.count_nonzero(change < 0)),
                             unchanged=int(np.count_nonzero(change == 0)))

    positive, negative = (np.asarray([truncated(row["probe_times"][offset::2], horizon) for row in base])
                          for offset in (1, 0))
    midpoint = np.asarray([row["probe_reference"] for row in base])
    step = original["coordinate_offset"]
    gradient = (positive - negative) / (2 * step)
    curvature = (positive + negative - 2 * midpoint[:, None]) / step ** 2
    drift = np.asarray([row["action_delta"] for row in base])
    volatility = np.asarray([row["action_variance_delta"] for row in extra])
    direction = np.einsum("ij,ij->i", gradient, drift)
    second_order = np.einsum("ij,ij->i", curvature, np.square(drift) + volatility) / 2
    linear = np.column_stack(([row["step"] for row in base], midpoint, np.linalg.norm(drift, axis=1),
                              np.linalg.norm(gradient, axis=1), direction))
    target = sum(by_component.values())
    augmented = np.column_stack((linear, second_order))
    prediction = evaluate(linear, augmented, target, scenes)
    slopes = []
    for train, _ in GroupKFold(5).split(augmented, groups=scenes):
        model = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(augmented[train], target[train].mean(axis=1))
        slopes.append(float(model[-1].coef_[-1] / model[0].scale_[-1]))
    result = dict(task=original["task"], reference=original["reference"], scenario_seed=original["scenario_seed"],
                  source_sha256=mixed["audit_sha256"], steps=mixed["simulator_steps"],
                  states=len(base), scenarios=len(np.unique(scenes)), effects=effects, curvature_prediction=prediction,
                  curvature_slopes=slopes,
                  passes_curvature_gate=prediction["scene_interval_95"][0] > 0)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
