"""Aggregate matched visual controls using the randomization unit as the seed."""

import json
from pathlib import Path

import numpy as np

from summarize import seed_summary
from summarize_pusht import outcome, pair, read


BASELINES = {
    "S08": ("original", "discrete", "interpolated"),
    "S09": ("frozen", "ft", "er", "mir", "selected"),
    "S10": ("single", "reconsider"),
    "S11": ("random", "nominal", "ft", "er", "mir", "inferred"),
    "S12": ("single", "reconsider", "history_mlp"),
    "S14": ("single", "defer_to_30", "reconsider"),
}


def summarize(rows, stage):
    result = {}
    for direction in ("old", "new"):
        cases = [r[direction] for r in rows]
        groups = {k: [r["methods"][k] for r in cases] for k in cases[0]["methods"]}
        differences = {f"{b}_vs_{a}": pair(groups[a], groups[b]) for i, a in enumerate(BASELINES[stage])
                       for b in BASELINES[stage][i+1:] if a in groups and b in groups}
        result[direction] = {"outcomes": {k: outcome(v) for k, v in groups.items()}, "paired_differences": differences}
        for mode in ("route", "route5", "route10", "learned_route"):
            if cases[0].get(mode) is not None:
                correctly_selected = [(np.asarray(c[mode]) == c["true_mode"]).astype(int).tolist() for c in cases]
                result[direction][f"{mode}_accuracy"] = outcome(correctly_selected)
        if "fit" in cases[0]:
            result[direction]["fit"] = {
                m: {k: seed_summary([float(np.mean(c["fit"][m][k])) for c in cases])
                    for k in ("matrix_rms", "probe_mse")} for m in cases[0]["fit"]}
        if "defer_to_30" in groups:
            revised = [np.asarray(c["route5"]) != np.asarray(c["route10"]) for c in cases]
            immediate, deferred = ([np.asarray(y) for y in groups[m]] for m in ("reconsider", "defer_to_30"))
            assert all(np.array_equal(a[~mask], b[~mask]) for a, b, mask in zip(immediate, deferred, revised))
            result[direction]["revised_routes"] = sum(int(mask.sum()) for mask in revised)
    result["wall_seconds"] = sum(r["seconds"] for r in rows)
    result["peak_cuda_bytes"] = max(r["peak_cuda_bytes"] or 0 for r in rows)
    result["completed_seeds"] = len(rows)
    for resource in ("retained_parameters_bytes", "replay_bytes", "router_bytes", "router_seconds"):
        if rows[0].get(resource) is not None:
            result[resource] = seed_summary([r[resource] for r in rows])
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = {}
    for folder in sorted((root / "runs").iterdir()):
        stage = folder.name[:3]
        if stage in BASELINES:
            rows = list(read(folder))
            if rows:
                report[folder.name] = summarize(rows, stage)
    resumed = [list(read(root / "runs" / folder)) for folder in ("S11d-tworoom-replay", "S11e-tworoom-replay-finish")]
    if [len(part) for part in resumed] == [3, 1]:
        report["S11-tworoom-replay-combined"] = summarize(resumed[0]+resumed[1], "S11")
    (root / "analysis" / "visual_followups.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
