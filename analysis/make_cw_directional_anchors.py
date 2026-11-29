"""Attach physical secant directions and a fixed derangement to CW-A3 anchors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def build(prior, support, output, curvature_support=None):
    metadata = json.loads(prior.read_bytes())
    tested = support.read_bytes()
    if not metadata["passes_support"] or not json.loads(tested)["summary"]["passes_development_gate"]:
        raise ValueError("The anchor support and directional preflight must both pass")
    data = prior.with_suffix(".npz")
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    if digest != metadata["dataset_sha256"]:
        raise ValueError("The source anchor archive does not match the measured labels")
    with np.load(data, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in ("observations", "means", "log_stds")}

    pairs, _, width = arrays["means"].shape
    amount = float(metadata["deltas"][1][1])
    if (metadata["intervention_steps"] != 5 or pairs != len(metadata["pair_indices"]) or pairs < 2 or amount <= 0
            or metadata["deltas"] != [[i, direction * amount] for i in range(width) for direction in (-1, 1)]):
        raise ValueError("The recorded interventions differ from the required paired coordinate design")
    time = np.asarray([[value if value is not None else metadata["horizon"] + 1
                        for value in metadata["trials"][sensitive]["perturbation_success_times"]]
                       for sensitive, _ in metadata["pair_indices"]], dtype=np.float64).reshape(pairs, width, 2)
    secants = (time[:, :, 1] - time[:, :, 0]) / (2 * amount)
    lengths = np.linalg.norm(secants, axis=1)
    if np.any(lengths == 0):
        raise ValueError("At least one of the selected anchors has no directional contrast")
    unit = (secants / lengths[:, None]).astype(np.float32)
    order = np.random.default_rng(20261223).permutation(pairs)
    derangement = np.empty_like(order)
    derangement[order] = np.roll(order, 1)
    directions = np.stack((unit, unit[derangement]), axis=1)

    extra = {}
    if curvature_support is not None:
        replication = curvature_support.read_bytes()
        audited = json.loads(replication)
        if (audited["reference"] != metadata["source"] or audited["scenario_seed"] == metadata["scenario_seed"]
                or not audited["passes_curvature_gate"] or sum(slope > 0 for slope in audited["curvature_slopes"]) < 4):
            raise ValueError("The independent curvature check must pass before training")
        center = np.asarray([metadata["trials"][i]["reference_first"] for i, _ in metadata["pair_indices"]])
        diagonal = (time.sum(axis=2) - 2 * center[:, None]) / (amount ** 2 * lengths[:, None])
        arrays["curvature"] = np.stack((diagonal, diagonal[derangement]), axis=1).astype(np.float32)
        extra["curvature_support_sha256"] = hashlib.sha256(replication).hexdigest()

    with output.with_suffix(".npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays, directions=directions)
    result = dict(source=metadata["source"], passes_support=True,
                  dataset_sha256=hashlib.sha256(output.with_suffix(".npz").read_bytes()).hexdigest(),
                  prior_dataset_sha256=digest, directional_support_sha256=hashlib.sha256(tested).hexdigest(),
                  pairs=pairs, intervention_steps=metadata["intervention_steps"],
                  secant_lengths=lengths.tolist(), shuffled_indices=derangement.tolist(), **extra)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--support", type=Path, required=True)
    parser.add_argument("--curvature-support", type=Path, help="passed independent five-step curvature audit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".json" or args.out.exists() or args.out.with_suffix(".npz").exists():
        parser.error("choose a new JSON and archive prefix")
    print(build(args.prior, args.support, args.out, args.curvature_support)["dataset_sha256"])


if __name__ == "__main__":
    main()
