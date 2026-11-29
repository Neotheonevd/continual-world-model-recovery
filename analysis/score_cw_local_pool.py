"""Compare endpoint and local exploration pools at a separate training snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score_cw_directional_generalization import interval
from score_cw_policy_block_audit import truncated


def evaluate(records, key, center, horizon):
    branches = [row[key] for row in records]
    scores = np.asarray([[trial["log_density"] for trial in row] for row in branches])
    mixture = np.logaddexp(scores[:, :, 0], scores[:, :, 1]) - np.log(2)
    log_weight = scores[:, :, 2] - mixture
    weight = np.exp(np.minimum(log_weight, np.log(5)))
    stable = np.exp(log_weight - log_weight.max())
    outcomes = np.asarray([truncated([trial["first_success"] for trial in row], horizon) for row in branches])
    expected = center + (weight * (outcomes - center[:, None])).mean(axis=1)
    info = dict(effective_fraction=float(stable.sum() ** 2 / (np.square(stable).sum() * stable.size)),
                clipped=int(np.count_nonzero(log_weight > np.log(5))), max_log_weight=float(log_weight.max()))
    return expected, outcomes.mean(axis=1), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    encoded = args.source.read_bytes()
    source = json.loads(encoded)
    mixture = json.loads(args.mixture.read_bytes())
    if mixture["source_sha256"] != hashlib.sha256(encoded).hexdigest():
        raise ValueError("The physical source and score input do not match")
    rows = mixture["records"]
    labels = source["records"]
    keys = [(row["scene_seed"], row["step"], row["state_sha256"]) for row in rows]
    if keys != [(row["scene_seed"], row["step"], row["state_sha256"]) for row in labels]:
        raise ValueError("Each comparison must use the same matched states")
    horizon = source["horizon"]
    scenes = np.asarray([row[0] for row in keys])
    center = np.asarray([row["probe_reference"] for row in labels], dtype=float)
    actual = np.asarray([truncated([pair[1] for pair in row["target"]], horizon) for row in rows])
    endpoint, _, endpoint_support = evaluate(rows, "source", center, horizon)
    local, unweighted_local, local_support = evaluate(rows, "local_pool", center, horizon)
    predictions = dict(endpoint=endpoint, local=local, unweighted_local=unweighted_local, original_actor=center)
    errors = {name: np.abs(actual - values[:, None]).mean(axis=1) for name, values in predictions.items()}
    scores = {name: dict(mae=float(errors[name].mean()), mean_estimate=float(values.mean()),
                         bias_95=interval(values - actual.mean(axis=1), scenes))
              for name, values in predictions.items()}
    gain = {name: interval(values - errors["local"], scenes) for name, values in errors.items() if name != "local"}
    result = dict(states=len(rows), scenes=len(np.unique(scenes)), task=source["task"], actual=float(actual.mean()),
                  new_noise_seed=mixture["target_noise_seed"], simulation_steps=mixture["simulator_steps"],
                  endpoint_support=endpoint_support, local_support=local_support, scores=scores, improvement_95=gain,
                  passes_development_gate=local_support["effective_fraction"] >= .4 and all(band[0] > 0 for band in gain.values()))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
