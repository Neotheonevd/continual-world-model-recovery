"""Score reuse of verified endpoint branches at an intermediate Actor."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score_cw_directional_generalization import interval
from score_cw_policy_block_audit import truncated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    encoded = args.source.read_bytes()
    source = json.loads(encoded)
    data = json.loads(args.mixture.read_bytes())
    if data["source_sha256"] != hashlib.sha256(encoded).hexdigest():
        raise ValueError("Use the original labelled endpoints")
    records = data["records"]
    keys = [(row["scene_seed"], row["step"]) for row in records]
    if keys != [(row["scene_seed"], row["step"]) for row in source["records"]]:
        raise ValueError("Expect a matching state for every trajectory")
    logp = np.asarray([[trial["log_density"] for trial in row["source"]] for row in records])
    mixture = np.logaddexp(logp[:, :, 0], logp[:, :, 1]) - np.log(2)
    logw = logp - mixture[:, :, None]
    if logw[:, :, :2].max() > np.log(2) + 1e-8:
        raise ValueError("The endpoint mixture weights must be bounded by two")
    capped = np.exp(np.minimum(logw, np.log(5)))
    middle = logw[:, :, 2]
    stable = np.exp(middle - middle.max())
    ess = float(stable.sum() ** 2 / np.square(stable).sum() / stable.size)
    horizon = source["horizon"]
    baseline = np.asarray([row["probe_reference"] for row in source["records"]], dtype=float)
    measured = np.asarray([truncated([trial["first_success"] for trial in row["source"]], horizon)
                           for row in records])
    difference = measured - baseline[:, None]
    estimates = {
        "clipped_mixture": ((capped[:, :, 2] - capped[:, :, 0]) * difference).mean(axis=1),
        "training_fraction": (measured[:, 1::2] - measured[:, ::2]).mean(axis=1) * (8 / 15),
    }
    probes = np.asarray([truncated(row["probe_times"], horizon) for row in source["records"]])
    direction = (probes[:, 1::2] - probes[:, ::2]) / (2 * source["coordinate_offset"])
    motion = np.asarray([row["action_delta"] for row in records])
    estimates["coordinate_direction"] = np.einsum("ij,ij->i", direction, motion)
    target = np.asarray([[truncated(pair, horizon) for pair in row["target"]] for row in records])
    actual = target[:, :, 1] - target[:, :, 0]
    scene = np.asarray([key[0] for key in keys])
    errors = {name: np.abs(actual - value[:, None]).mean(axis=1) for name, value in estimates.items()}
    metrics = {name: dict(mean_predicted=float(value.mean()),
                          bias_95=interval(value - actual.mean(axis=1), scene), mae=float(errors[name].mean()))
               for name, value in estimates.items()}
    comparisons = {name: interval(error - errors["clipped_mixture"], scene)
                   for name, error in errors.items() if name != "clipped_mixture"}
    result = dict(states=len(records), scenarios=len(np.unique(scene)), simulation_steps=data["simulator_steps"],
                  target_noise_seed=data["target_noise_seed"], target_mean_delay=float(actual.mean()),
                  target_mean_95=interval(actual.mean(axis=1), scene),
                  endpoint_overlap=float((capped[:, :, 0] * capped[:, :, 1]).mean()),
                  middle_effective_fraction=ess, middle_log_weight_max=float(middle.max()),
                  middle_clipped_count=int(np.count_nonzero(middle > np.log(5))), predictors=metrics,
                  mixture_improvement_95=comparisons,
                  passes_development_gate=ess >= .4 and all(band[0] > 0 for band in comparisons.values()))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
