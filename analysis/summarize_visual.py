"""Summarize paired visual tests with whole experiment seeds as replicates."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from summarize import read_experiment, seed_summary


RUNS = {
    "V02": "V02-visual-confirmation", "V03": "V03-hidden-identification",
    "V04c": "V04c-native-rgb", "V05": "V05-visual-response", "V06": "V06-visual-oracle",
    "V07": "V07-visual-action-gap", "V08": "V08-visual-ftl", "V09": "V09-visual-probe-gap",
    "V10": "V10-visual-active-probe", "V11": "V11-visual-probe-noise",
    "V12": "V12-visual-adapt-probe", "V04d": "V04d-native-rgb",
    "V13": "V13-native-terminated", "V13b": "V13b-native-terminated",
}
METHOD_METRICS = ("failure", "mean_new_mse", "mean_old_mse", "seconds")


def by_family(rows):
    families = defaultdict(dict)
    for config, meta, data in rows:
        if meta["status"] == "ok":
            families[config.get("family", "inverted_pendulum")][config["seed"]] = data
    return families


def paired(first, second, metric, multiplier=1):
    return seed_summary([multiplier * (first[s][metric] - second[s][metric])
                         for s in sorted(first.keys() & second.keys())])


def methods(rows):
    groups = defaultdict(dict)
    for seed, record in rows.items():
        for method, detail in record["methods"].items():
            groups[method][seed] = detail
    return groups


def peak(rows, metric):
    return max((r[metric] for r in rows.values() if r.get(metric) is not None), default=None)


def performance(rows):
    groups = methods(rows)
    measures = {m: {k: seed_summary([r[k] for r in group.values() if k in r])
                    for k in METHOD_METRICS if any(k in r for r in group.values())}
                for m, group in groups.items()}
    return {"n": len(rows), "methods": measures,
            "random_failure": seed_summary([r["random"]["failure"] for r in rows.values() if "random" in r]),
            "viability_reduction_pp": {m: paired(group, groups["viability"], "failure", 100)
                                       for m, group in groups.items() if m not in ("nominal", "viability")}
            if "viability" in groups else {},
            "wall_seconds_sum": sum(r["seconds"] for r in rows.values()),
            "peak_cuda_allocated": peak(rows, "peak_cuda_allocated"),
            "peak_cuda_reserved": peak(rows, "peak_cuda_reserved")}


def summarize_responses(rows):
    by_strategy = {strategy: {s: r["strategies"][strategy] for s, r in rows.items()}
                   for strategy in ("history", "response", "misaligned")}
    baseline = methods(by_strategy["response"])
    contrasts = {}
    for strategy in ("history", "misaligned"):
        against = methods(by_strategy[strategy])
        contrasts[strategy] = {m: paired(against[m], baseline[m], "failure", 100)
                               for m in sorted(against.keys() & baseline.keys())}
    return {"strategies": {s: performance(g) for s, g in by_strategy.items()},
            "response_reduction_pp": contrasts, "wall_seconds_sum": sum(r["seconds"] for r in rows.values())}


def summarize_identification(rows):
    return {name: {"same_observed": seed_summary([r[name]["same_observed"] for r in rows.values()]),
                   "failure_label_disagreement": seed_summary([r[name]["failure_label_disagreement"] for r in rows.values()]),
                   "accuracy": {k: seed_summary([r[name]["precision"][k] for r in rows.values()])
                                for k in next(iter(rows.values()))[name]["precision"]}}
            for name in ("zero", "excitation")}


def summarize_gaps(rows):
    first = next(iter(rows.values()))["comparisons"]
    return {setting: {k: seed_summary([r["comparisons"][setting][k] for r in rows.values()
                                      if r["comparisons"][setting][k] is not None])
                      for k in fields}
            for setting, fields in first.items()}


def summarize_probe(rows):
    groups = methods(rows)
    return {"failure": {m: seed_summary([r["failure"] for r in data.values()]) for m, data in groups.items()},
            "paired_vs_expected_pp": {m: paired(groups["expected"], data, "failure", 100)
                                      for m, data in groups.items()},
            "recourse_vs_robust_pp": paired(groups["robust"], groups["recourse"], "failure", 100),
            "accuracy_step2": {m: seed_summary([r["accuracy_by_step"][1] for r in data.values()])
                               for m, data in groups.items()},
            "wall_seconds_sum": sum(r["seconds"] for r in rows.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / "runs"
    records = {name: by_family(read_experiment(source / directory)) for name, directory in RUNS.items()}
    summaries = {name: {} for name in records}
    for name, families in records.items():
        for family, rows in families.items():
            if name == "V03":
                report = summarize_identification(rows)
            elif name == "V05":
                report = summarize_responses(rows)
            elif name in ("V07", "V09"):
                report = summarize_gaps(rows)
            elif name == "V10":
                report = summarize_probe(rows)
            elif name == "V11":
                report = {level: summarize_probe({s: {"methods": r["levels"][level],
                                                     "seconds": sum(m["seconds"] for m in r["levels"][level].values())}
                                                 for s, r in rows.items()})
                          for level in next(iter(rows.values()))["levels"]}
            else:
                report = performance(rows)
            summaries[name][family] = report
    for family, unhinted in records["V02"].items():
        original = methods(unhinted)
        if hinted := records["V06"].get(family):
            oracle = methods(hinted)
            effect = lambda group, s: group["scale"][s]["failure"] - group["viability"][s]["failure"]
            summaries["V06"][family]["hint_effect_on_guard_gain_pp"] = seed_summary([
                100 * (effect(oracle, s) - effect(original, s)) for s in sorted(hinted.keys() & unhinted.keys())])
        if ftl := records["V08"].get(family):
            baseline = methods(ftl)["ftl"]
            summaries["V08"][family]["ftl_reduction_pp"] = {name: paired(data, baseline, "failure", 100)
                                                             for name, data in original.items()}
    for family, rows in records["V12"].items():
        groups = methods(rows)
        summaries["V12"][family]["conditional_reduction_pp"] = {
            m: paired(data, groups["conditional"], "failure", 100) for m, data in groups.items()}
        summaries["V12"][family]["new_mse_relative_to_scale"] = seed_summary([
            groups["conditional"][s]["mean_new_mse"] / r["mean_new_mse"] - 1
            for s, r in groups["scale"].items()])
    native = "inverted_pendulum"
    terminated = {**records["V13"].get(native, {}), **records["V13b"].get(native, {})}
    if terminated:
        summaries["native_terminated"] = performance(terminated)
    result = json.dumps(summaries, indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
