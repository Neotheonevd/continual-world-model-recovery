"""Summarize paired visual identification and guarded probe experiments."""

import json
from pathlib import Path

import numpy as np

from summarize import seed_summary
from summarize_pusht import outcome, pair, read


def domain(results):
    selection = np.concatenate([x["selected"] for x in results])
    expected = np.concatenate([np.full(len(x["selected"]), x["source_index"]) for x in results])
    outcomes = {m: [x["methods"][m] for x in results] for m in results[0]["methods"]}
    inf, matched = (np.concatenate(outcomes[m]) for m in ("inferred", "identified"))
    correct = selection == expected
    assert np.array_equal(inf[correct], matched[correct])
    return {"methods": {m: outcome(r) for m,r in outcomes.items()},
            "correct_routes": int(correct.sum()), "scenes": len(correct),
            "wrong_route_lost": int(((matched > inf) & ~correct).sum()),
            "wrong_route_gained": int(((matched < inf) & ~correct).sum()),
            "inferred_vs_nominal": pair(outcomes["nominal"], outcomes["inferred"]),
            "inferred_vs_latest": pair(outcomes["latest"], outcomes["inferred"]),
            "probe_metrics": [x["probe_metrics"] for x in results if x.get("probe_metrics")]}


def summarize(rows):
    phases = {"planned": {k: domain([x[k] for x in rows]) for k in ("old", "new")}}
    for m in rows[0].get("probe_variants", {}):
        phases[m] = {k: domain([x["probe_variants"][m][k] for x in rows]) for k in ("old", "new")}
        phases[m]["seconds"] = seed_summary([x["probe_variants"][m]["seconds"] for x in rows])
        phases[m]["versus_planned"] = {
            k: pair([x[k]["methods"]["inferred"] for x in rows],
                    [x["probe_variants"][m][k]["methods"]["inferred"] for x in rows]) for k in ("old", "new")}
    return {"seeds": len(rows), "probe_choices": phases, "adapter_bytes": rows[0]["adapter_bytes"],
            "train_seconds": seed_summary([x["training_seconds"] for x in rows]),
            "seconds": sum(x["seconds"] for x in rows),
            "peak_cuda_bytes": max(x["peak_cuda_bytes"] for x in rows)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = {}
    for name in ("S06-pusht-context", "S06-reacher-context", "S07-pusht-active", "S07-reacher-active"):
        rows = list(read(root / "runs" / name))
        if len(rows) == 4:
            result[name] = summarize(rows)
    (root / "analysis" / "visual_context.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
