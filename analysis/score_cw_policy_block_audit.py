"""Score directional predictions on actual independently replayed policy blocks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from score_cw_directional_generalization import interval, predictions


def truncated(times, horizon):
    return np.asarray([horizon + 1 if time is None else time for time in times], dtype=float)


def evaluate(base, extra, effects, scenes):
    split = tuple(GroupKFold(5).split(base, groups=scenes))
    target = effects.mean(axis=1)
    samples = np.repeat(np.arange(len(target)), effects.shape[1])
    best = predictions(extra, target, split)
    control = predictions(base, target, split)
    losses = {name: np.abs(effects - pred[:, None]).mean(axis=1)
              for name, pred in (("base", control), ("plus_direction", best))}
    gain = losses["base"] - losses["plus_direction"]
    harmful = effects.ravel() > 0
    return dict(mae={name: float(error.mean()) for name, error in losses.items()},
                harmful_auc={name: float(roc_auc_score(harmful, pred[samples]))
                             for name, pred in (("base", control), ("plus_direction", best))},
                mae_improvement=float(gain.mean()), scene_interval_95=interval(gain, scenes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    encoded = args.raw.read_bytes()
    raw = json.loads(encoded)
    data = raw["records"]
    horizon = raw["horizon"]
    scenes = np.asarray([row["scene_seed"] for row in data])
    times = np.asarray([truncated(row["probe_times"], horizon) for row in data])
    gradients = (times[:, 1::2] - times[:, ::2]) / (2 * raw["coordinate_offset"])
    delta = np.asarray([row["action_delta"] for row in data])
    directional = np.einsum("ij,ij->i", gradients, delta)
    base = np.column_stack(([row["step"] for row in data], [row["probe_reference"] for row in data],
                            np.linalg.norm(delta, axis=1), np.linalg.norm(gradients, axis=1)))
    outcomes = np.asarray([[truncated(pair, horizon) for pair in row["paired_first_success"]] for row in data])
    effects = outcomes[:, :, 1] - outcomes[:, :, 0]
    primary = evaluate(base, np.column_stack((base, directional)), effects, scenes)
    stronger = np.column_stack((base, delta))
    observed = effects.mean(axis=1)
    result = dict(task=raw["task"], input_sha256=hashlib.sha256(encoded).hexdigest(),
                  scenario_seed=raw["scenario_seed"], nominal_scenes=len(raw["scenes"]),
                  included_states=len(scenes), included_scenes=len(np.unique(scenes)),
                  simulation_steps=raw["environment_steps"], future_seeds=effects.shape[1],
                  mean_actual_delay=float(observed.mean()), mean_actual_delay_95=interval(observed, scenes),
                  future_effect_correlation=float(np.corrcoef(effects.T)[0, 1]),
                  direction_effect_correlation=float(np.corrcoef(directional, observed)[0, 1]),
                  harmful_pairs=int(np.count_nonzero(effects > 0)), beneficial_pairs=int(np.count_nonzero(effects < 0)),
                  no_effect_pairs=int(np.count_nonzero(effects == 0)), primary=primary,
                  control_signed_action_delta=evaluate(stronger, np.column_stack((stronger, directional)),
                                                       effects, scenes),
                  passes_direction_gate=primary["scene_interval_95"][0] > 0)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
