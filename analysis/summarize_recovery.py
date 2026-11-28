"""Aggregate response, takeover and reachability comparisons by seed."""

import json
from pathlib import Path

import numpy as np

from summarize import read_experiment, seed_summary


RUNS = {
    "Q00": "Q00-closed-loop-recovery", "Q01": "Q01-physical-reachability",
    "Q02": "Q02-state-recovery", "Q03": "Q03-time-to-irreversibility",
    "Q04": "Q04-reachability-bounds",
    "Q05": "Q05-directional-recoverability",
    "Q06": "Q06-directional-frontier",
    "Q07": "Q07-witness-update",
    "Q08": "Q08-search-shift",
}
EFFECTS = (
    "search_effect", "scorer_effect", "interaction", "newly_failed", "newly_rescued",
    "net_update_failure", "open_delta", "first_action_delta", "delta_disagreement",
)
COUNTS = ("open_harm_rescued", "open_harm_count", "missed_first_action_harm", "first_action_harm_count")
REACH = ("queries", "both_physically_viable", "neither_physically_viable", "reference_disagrees_in_both_viable",
         "choice_changed", "physical_harm", "reference_harm", "reference_harm_without_physical_harm",
         "physical_harm_without_reference_harm", "physical_rescue", "reference_rescue")


def summarize_audits(rows):
    results = {}
    first = rows[0]["audits"]
    for name, prototype in first.items():
        data = [row["audits"][name] for row in rows]
        results[name] = {
            "effects": {field: seed_summary([r[field] for r in data]) for field in EFFECTS},
            "failure": {m: seed_summary([r["failure"][m] for r in data]) for m in prototype["failure"]},
            "blocks": {f"{a}-{b}": seed_summary([r["block_effects"][i] for r in data])
                       for i, (a, b) in enumerate(zip(prototype["cut_steps"], prototype["cut_steps"][1:]))},
            "open_bank": {m: {k: seed_summary([r["open_bank"][m][k] for r in data])
                              for k in prototype["open_bank"][m]} for m in prototype["open_bank"]},
            "counts": {k: sum(r[k] for r in data) for k in COUNTS},
        }
    if "mse" in rows[0]:
        results["mse"] = {m: {k: seed_summary([r["mse"][m][k] for r in rows]) for k in ("new", "old")}
                          for m in rows[0]["mse"]}
    if "training" in rows[0]:
        results["held_out_new_mse"] = {m: seed_summary([r["training"][m]["new_mse"] for r in rows])
                                       for m in rows[0]["training"]}
    return results


def count_reachability(rows):
    per_seed = [{k: sum(s[k] for s in r["snapshots"]) for k in REACH} for r in rows]
    return {
        "counts": {k: sum(r[k] for r in per_seed) for k in REACH},
        "seed_values": per_seed,
        "per_seed_rate": {k: seed_summary([r[k] / r["queries"] for r in per_seed])
                          for k in REACH if k != "queries"},
        "simulator_max_error": max(r["simulator_max_error"] for r in rows),
    }


def timing(rows):
    results = {}
    for model in rows[0]["outcomes"]:
        data = [r["outcomes"][model] for r in rows]
        counts = ("starts", "initially_impossible", "failed", "entered_unrecoverable", "lead_ge_2",
                  "open_plan_false_alarms", "recoverable_action_queries")
        checks = {key: sum(r[key] for r in data) for key in counts}
        results[model] = {"counts": checks,
                          "absolute_failure": seed_summary([r["failed"] / r["starts"] for r in data]),
                          "lead_ge_2_given_exit": seed_summary([r["lead_ge_2"] / r["entered_unrecoverable"]
                                                               for r in data if r["entered_unrecoverable"]]),
                          "mean_lead_per_seed": seed_summary([sum(r["lead_steps"]) / len(r["lead_steps"])
                                                              for r in data if r["lead_steps"]]),
                          "lead_steps": [x for r in data for x in r["lead_steps"]]}
        assert checks["failed"] == checks["initially_impossible"] + checks["entered_unrecoverable"]
    return results


def bounds(rows):
    snapshots = [s for r in rows for s in r["snapshots"]]
    values = {name: [sum(s["bounds"][name][i] for s in snapshots) for i in (0, 1)]
              for name in snapshots[0]["bounds"]}
    totals = {key: sum(r[key] for r in snapshots) for key in ("queries", "true_harm", "extra_witnesses")}
    return {"counts": totals, "bound_counts": values,
            "bound_rates": {k: [n / totals["queries"] for n in pair] for k, pair in values.items()}}


def classify(labels, score):
    labels = np.asarray(labels, dtype=bool)
    score = np.asarray(score)
    pos, neg = score[labels], score[~labels]
    if not len(pos) or not len(neg):
        return None
    ordering = pos[:, None] - neg[None]
    return float((ordering > 0).mean() + 0.5 * (ordering == 0).mean())


def direction(rows, label="harm"):
    levels = sorted({k for r in rows for k in r["scores"]})
    report = {"all_queries": sum(r["queries"] for r in rows), "scales": {}}
    for level in levels:
        groups = [r["scores"][level] for r in rows if level in r["scores"]]
        methods = [key for key in groups[0] if key not in ("harm", "adaptive_harm")]
        auc = {m: [classify(r[label], r[m]) for r in groups] for m in methods}
        report["scales"][level] = {"eligible": sum(len(r[label]) for r in groups),
                                  "harm": int(sum(sum(r[label]) for r in groups)),
                                  "auc": {m: seed_summary([x for x in values if x is not None])
                                          for m, values in auc.items()},
                                  "paired_tangent_minus": {m: seed_summary([a - b for a, b in zip(auc["tangent"], series)
                                                                             if a is not None and b is not None])
                                                           for m, series in auc.items() if m != "tangent"},
                                  "class_flip_error": {m: seed_summary([float(np.mean((np.asarray(r[m]) > 0) != r[label]))
                                                                         for r in groups])
                                                       for m in ("tangent", "direct_only", "old_winners")}}
    return report


def direction_frontier(rows):
    return {"fixed_bank": direction(rows), "adaptive_search": direction(rows, "adaptive_harm")}


def witness_update(rows):
    results = {"frontier_queries": sum(r["frontier"]["queries"] for r in rows), "methods": {}}
    for name in rows[0]["held_mse"]:
        results["methods"][name] = {
            "frontier": {k: sum(r["frontier"]["counts"][name][k] for r in rows) for k in ("harm", "rescue", "wrong")},
            "closed_failure": seed_summary([r["closed"][name]["failure"] for r in rows]),
            "held_mse": {d: seed_summary([r["held_mse"][name][d] for r in rows]) for d in ("new", "old")},
            "paired_failure_vs_ft": seed_summary([r["closed"][name]["failure"] - r["closed"]["ft"]["failure"] for r in rows]),
        }
    return results


def search_shift(rows):
    result = {}
    for scale in ("0.25", "0.5", "1.0"):
        groups = [[c[scale] for c in r["labels"]] for r in rows]
        counts = ("old_query_count", "eligible_both", "missing_viable", "missing_nonviable", "all_adaptive_harm")
        summary = {key: sum(x[key] for group in groups for x in group) for key in counts}
        separations = {"linearization": [], "candidate_set": []}
        linear_flips = search_flips = direct_flips = only_linear = only_search = 0
        for group in groups:
            values = np.asarray([line for entry in group for line in entry["gaps"]])
            if not len(values):
                continue
            forecast, fixed, moved, _old = values.T
            errors = (fixed - forecast, moved - fixed)
            for key, error in zip(separations, errors):
                separations[key].append(float(np.mean(np.abs(error))))
            same_support_flip = (forecast < 0) != (fixed < 0)
            moved_support_flip = (fixed < 0) != (moved < 0)
            linear_flips += int(same_support_flip.sum())
            search_flips += int(moved_support_flip.sum())
            direct_flips += int(((forecast < 0) != (moved < 0)).sum())
            only_linear += int((same_support_flip & ~moved_support_flip).sum())
            only_search += int((moved_support_flip & ~same_support_flip).sum())
        summary.update(mean_absolute_gap={key: seed_summary(v) for key, v in separations.items()},
                       linear_flips=linear_flips, search_flips=search_flips, forecast_disagreements=direct_flips,
                       solely_linear=only_linear, solely_search=only_search)
        result[scale] = summary
    return result


def main():
    here = Path(__file__).resolve().parent
    output = {}
    for name, folder in RUNS.items():
        groups = {}
        for config, meta, metric in read_experiment(here.parent / "runs" / folder):
            if meta["status"] == "ok":
                groups.setdefault(config["family"], []).append(metric)
        summary = {"Q01": count_reachability, "Q03": timing, "Q04": bounds, "Q05": direction,
                   "Q06": direction_frontier, "Q07": witness_update, "Q08": search_shift}.get(name, summarize_audits)
        output[name] = {k: summary(rows) for k, rows in groups.items()}
    (here / "recovery.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
