"""Aggregate paired continual PushT control and takeover comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize import seed_summary


EXPERIMENTS = {"S03-pusht-continual": 8, "S04-pusht-witness": 4,
               "S05-pusht-pipeline": 4, "S05-reacher-pipeline": 4}


def read(root):
    for meta in sorted(root.glob("*/metadata.json")):
        if json.loads(meta.read_text(encoding="utf-8"))["status"] == "ok":
            yield json.loads((meta.parent / "metrics.json").read_text(encoding="utf-8"))


def outcome(values):
    return {"successes": sum(map(sum, values)), "trials": sum(map(len, values)),
            "success": seed_summary([float(np.mean(row)) for row in values])}


def pair(left, right):
    sign = [np.asarray(b) - np.asarray(a) for a, b in zip(left, right)]
    return {"newly_succeeded": sum(int((x > 0).sum()) for x in sign),
            "newly_failed": sum(int((x < 0).sum()) for x in sign),
            "delta_success": seed_summary([float(x.mean()) for x in sign])}


def summarize(rows):
    by_seed = [r["methods"] for r in rows]
    methods = {}
    for name in by_seed[0]:
        variants = [r[name] for r in by_seed]
        methods[name] = {}
        for domain in ("old", "new"):
            values = [v[domain]["outcomes"] for v in variants]
            methods[name][domain] = outcome(values)
            methods[name][domain]["relative_to_frozen"] = pair([r["frozen"][domain]["outcomes"] for r in by_seed], values)
            methods[name][domain]["relative_to_ft"] = pair([r["ft"][domain]["outcomes"] for r in by_seed], values)
            errors = [v[f"{domain}_mse"] if f"{domain}_mse" in v else v["phases"][-1][f"{domain}_mse"] for v in variants]
            methods[name][domain]["mse"] = seed_summary(errors)
    result = {"completed_seeds": len(rows), "methods": methods, "total_seconds": sum(r["seconds"] for r in rows),
              "peak_cuda_bytes": max(r.get("peak_cuda_bytes") or 0 for r in rows)}
    if "takeover" in rows[0]:
        takeover_success = [(r["methods"]["frozen"]["old"], r["takeover"]["ft_then_frozen"],
                             r["takeover"]["frozen_then_ft"], r["methods"]["ft"]["old"]) for r in rows]
        keys = ("frozen_frozen", "ft_frozen", "frozen_ft", "ft_ft")
        result["takeover"] = {k: outcome([r[i]["outcomes"] for r in takeover_success]) for i, k in enumerate(keys)}
        assert all(fr["first_plan"] == fr_ft["first_plan"] and ft["first_plan"] == ft_fr["first_plan"]
                   for fr, ft_fr, fr_ft, ft in takeover_success)
        y0, y1, y2, y3 = np.asarray([[np.mean(v["outcomes"]) for v in i] for i in takeover_success]).T
        result["first_half_effect"] = seed_summary((.5 * (y1 - y0 + y3 - y2)).tolist())
        result["last_half_effect"] = seed_summary((.5 * (y2 - y0 + y3 - y1)).tolist())
        result["takeover_interaction"] = seed_summary((y3 - y1 - y2 + y0).tolist())
    if "archive" in rows[0]:
        result["repair"] = {name: [{**r["repair"][name], **r["archive"]} for r in rows] for name in rows[0]["repair"]}
    if "phases" in rows[0]:
        phases = [phase for row in rows for phase in row["phases"]]
        result["training_seconds"] = {m: sum(p["train_seconds"][m] for p in phases) for m in phases[0]["train_seconds"]}
        result["witness_seconds"] = sum(p["archive_seconds"] for p in phases)
        result["repair_seconds"] = {m: sum(p["repairs"][m]["seconds"] for p in phases) for m in phases[0]["repairs"]}
        result["max_witness_bytes"] = max(p["witness_bytes"] for p in phases)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    reports = {}
    for run, expected in EXPERIMENTS.items():
        rows = list(read(base / "runs" / run))
        if len(rows) == expected or (rows and args.allow_partial):
            reports[run] = summarize(rows)
    if args.allow_partial:
        print(json.dumps(reports, indent=2))
    else:
        (base / "analysis" / "pusht_continual.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
