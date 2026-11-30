"""Audit paired v1 physical-transfer results and retain the individual scenes."""

import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def summarize(root):
    config = read(root / "config.json")
    status = read(root / "status.json")
    if status["status"] != "complete" or not config["v1_validation"]:
        raise ValueError(f"Validation run is incomplete: {root}")
    if len(config["episode"]) != 48 or len(set(config["episode"])) != 48:
        raise ValueError(f"Unexpected validation scene count: {root}")
    witnesses = read(root / "witnesses.json")
    rng = np.random.default_rng(7613)
    draws = rng.integers(48, size=(5000, 48))
    output = {}
    for profile, valid in witnesses.items():
        methods = {arm: read(root / f"{arm}-{profile}.json")
                   for arm in ("replay", "freeze", "update", "oracle_update")}
        hits = {arm: np.asarray(value["hit"]) > 0 for arm, value in methods.items()}
        if any(len(vector) != len(valid) or vector.shape != (48,) for vector in hits.values()):
            raise ValueError(f"Invalid pairing for {root}: {profile}")
        comparisons = {}
        for arm, control in (("update", "freeze"), ("update", "replay"), ("oracle_update", "update")):
            delta = hits[arm].astype(int) - hits[control]
            comparisons[f"{arm}_vs_{control}"] = {
                "success_difference": float(delta.mean()),
                "left_only": int(np.count_nonzero(delta > 0)),
                "right_only": int(np.count_nonzero(delta < 0)),
                "scene_bootstrap95": np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
            }
        output[profile] = {
            "successes": {arm: int(vector.sum()) for arm, vector in hits.items()},
            "witness_count": int(np.count_nonzero(valid)),
            "comparisons": comparisons,
            "methods": methods,
        }
    return {"config": config, "status": status, "witnesses": witnesses, "profiles": output}


if __name__ == "__main__":
    results = {task: summarize(Path(f"runs/B76-{task}-physical-transfer"))
               for task in ("pusht", "reacher")}
    path = Path("analysis/lewm_v1_physical_transfer_results.json")
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
