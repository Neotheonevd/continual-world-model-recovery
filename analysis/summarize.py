"""Aggregate independent seed runs without treating queries as replicates."""

import argparse
import collections
import json
from pathlib import Path
import statistics

import numpy as np


def read_experiment(path):
    rows = []
    for config in sorted(path.glob("*/config.json")):
        folder = config.parent
        metadata = json.loads((folder / "metadata.json").read_text())
        metrics = folder / "metrics.json"
        rows.append((json.loads(config.read_text()), metadata,
                     json.loads(metrics.read_text()) if metrics.exists() else None))
    return rows


def seed_summary(values):
    vector = np.asarray(values, dtype=float)
    if not len(vector):
        return {"n": 0}
    summary = {"n": len(vector), "mean": float(vector.mean()), "values": vector.tolist()}
    if len(vector) > 1:
        summary["sd"] = statistics.stdev(vector.tolist())
        # Paired, seed-level descriptive interval, with a fixed bootstrap stream.
        rng = np.random.default_rng(844)
        means = rng.choice(vector, size=(10_000, len(vector)), replace=True).mean(axis=1)
        summary["bootstrap_ci95"] = np.quantile(means, [0.025, 0.975]).tolist()
    return summary


def summarize_baselines(rows):
    groups = collections.defaultdict(dict)
    for cfg, metadata, data in rows:
        if metadata["status"] != "ok":
            continue
        groups[cfg["family"], cfg["noise"], cfg["method"]][cfg["seed"]] = data
    keys = ("primary_old_regret", "random_old_regret", "current_regret", "old_mse",
            "shifted_old_regret", "wall_seconds", "cuda_peak_reserved_bytes")
    table = []
    for (family, noise, method), seed_map in sorted(groups.items()):
        control = groups.get((family, noise, "uniform"), {})
        replay = [r["budget"]["replay_groups"] for r in seed_map.values()]
        total = [r["budget"]["train_groups"] for r in seed_map.values()]
        delta = [seed_map[s]["primary_old_regret"] - control[s]["primary_old_regret"]
                 for s in sorted(set(seed_map) & set(control))]
        table.append({"family": family, "noise": noise, "method": method,
                      "paired_vs_uniform": seed_summary(delta),
                      "train_groups": sorted(set(total)), "replay_groups": sorted(set(replay)),
                      **{key: seed_summary([r[key] for r in seed_map.values() if r[key] is not None])
                         for key in keys}})
    return table


def summarize_propagation(rows):
    groups = collections.defaultdict(list)
    for cfg, metadata, data in rows:
        if metadata["status"] == "ok":
            groups[(cfg["family"], cfg["horizon"])].append(data)
    table = []
    for (family, horizon), values in sorted(groups.items()):
        comparisons = sorted(values[0]["auroc"])
        metrics = {name: seed_summary([v["auroc"][name] for v in values if v["auroc"][name] is not None])
                   for name in comparisons}
        contrasts = {name: seed_summary([v["auroc"]["linear"] - v["auroc"][name]
                                         for v in values if v["auroc"]["linear"] is not None
                                         and v["auroc"][name] is not None])
                     for name in comparisons if name != "linear"}
        table.append({"family": family, "horizon": horizon, "auroc": metrics,
                      "paired_linear_minus": contrasts,
                      "positive_per_seed": [v["harmful"] for v in values],
                      "eligible_per_seed": [v["eligible"] for v in values],
                      "median_wall_seconds": statistics.median(v["wall_seconds"] for v in values)})
    return table


def summarize_protection(rows):
    groups = collections.defaultdict(list)
    for cfg, metadata, data in rows:
        if metadata["status"] == "ok":
            groups[cfg["family"]].append(data["summary"])
    table = []
    for family, values in sorted(groups.items()):
        for method in sorted(values[0]):
            metrics = {key: seed_summary([v[method][key] for v in values])
                       for key in values[0][method]}
            baseline = ({"propagate_cem": "scale_cem_error", "search_trace": "scale_trace_error",
                         "viability": "scale_viability_error", "path_ranking": "scale_viability_error"}
                        .get(method, "scale_error"))
            harm_diff = seed_summary([v[method]["harmful_fraction"] - v[baseline]["harmful_fraction"]
                                      for v in values])
            actual_gain = np.mean([v["hold"]["new_mse"] - v[method]["new_mse"] for v in values])
            full_gain = np.mean([v["hold"]["new_mse"] - v["full"]["new_mse"] for v in values])
            optional = {}
            if "mpc_final" in metrics:
                optional["paired_mpc_vs_scale_error"] = seed_summary([
                    v[method]["mpc_final"] - v[baseline]["mpc_final"] for v in values])
            table.append({"family": family, "method": method, "metrics": metrics,
                          "scale_comparator": baseline,
                          "adaptation_ratio": float(actual_gain / full_gain) if full_gain else None,
                          "paired_harm_vs_scale_error": harm_diff, **optional})
    return table


def summarize_continual(rows):
    groups = collections.defaultdict(list)
    for cfg, meta, data in rows:
        if meta["status"] == "ok":
            groups[(cfg["family"], cfg["width"])].append(data["methods"])
    table = []
    for (family, width), values in sorted(groups.items()):
        for method in sorted(values[0]):
            result = {key: seed_summary([v[method][key] for v in values])
                      for key in values[0][method] if key != "stages"}
            deltas = {}
            for control in ("full", "scale_90", "scale_75", "uniform_replay", "margin", "mse",
                            "propagate", "path_ranking", "scale_viability"):
                if control not in values[0]:
                    continue
                deltas[control] = {key: seed_summary([v[method][key] - v[control][key] for v in values])
                                   for key in ("old_regret", "new_mse", "mpc_final")}
            table.append({"family": family, "width": width, "method": method,
                          "metrics": result, "paired_differences": deltas})
    return table


def summarize_mixture(rows):
    families = collections.defaultdict(list)
    for config, meta, data in rows:
        if meta["status"] == "ok":
            families[config["family"]].append(data)
    result = []
    for family, data in sorted(families.items()):
        auc = {key: seed_summary([r["auroc"][key] for r in data if r["auroc"][key] is not None])
               for key in data[0]["auroc"]}
        brier = {key: seed_summary([r["brier"][key] for r in data]) for key in data[0]["brier"]}
        contrasts = {key: seed_summary([r["auroc"]["mixture_linear"] - r["auroc"][key]
                                        for r in data if r["auroc"]["mixture_linear"] is not None
                                        and r["auroc"][key] is not None])
                     for key in data[0]["auroc"] if key != "mixture_linear"}
        reduced_brier = seed_summary([1 - r["brier"]["mixture_linear"] / r["brier"]["mean_probability"]
                                      for r in data if r["brier"]["mean_probability"] > 0])
        result.append({"family": family, "auroc": auc, "brier": brier,
                       "paired_auc_difference_from_linear": contrasts,
                       "relative_brier_reduction_from_mean_direction": reduced_brier,
                       "harmful_per_seed": [r["harmful"] for r in data]})
    return result


def summarize_scenarios(rows):
    groups = collections.defaultdict(list)
    for config, meta, data in rows:
        if meta["status"] == "ok":
            for record in data["measurements"]:
                groups[config["family"], record["scenarios"]].append(record)
    output = [{"family": family, "scenarios": count,
             "linear_ms": seed_summary([r["linear"]["median_ms"] for r in data]),
             "full_ms": seed_summary([r["full_vmap"]["median_ms"] for r in data]),
             "full_over_linear": seed_summary([r["full_vmap"]["median_ms"] / r["linear"]["median_ms"]
                                               for r in data]),
             "flip_disagreement": seed_summary([r["rank_flip_disagreement"] for r in data]),
             "forecast_l1": seed_summary([r["probability_mean_abs_error"] for r in data]),
             "linear_peak_bytes": max(r["linear"]["peak_incremental_bytes"] for r in data),
             "full_peak_bytes": max(r["full_vmap"]["peak_incremental_bytes"] for r in data)}
            for (family, count), data in sorted(groups.items())]
    for record in output:
        data = groups[record["family"], record["scenarios"]]
        if "quadratic" in data[0]:
            record["quadratic_ms"] = seed_summary([r["quadratic"]["median_ms"] for r in data])
            record["quadratic_speedup"] = seed_summary([
                r["full_vmap"]["median_ms"] / r["quadratic"]["median_ms"] for r in data])
            record["quadratic_flip_disagreement"] = seed_summary([
                r["quadratic_flip_disagreement"] for r in data])
            record["quadratic_peak_bytes"] = max(r["quadratic"]["peak_incremental_bytes"] for r in data)
    return output


def summarize_terminal(rows):
    groups = collections.defaultdict(list)
    for config, meta, data in rows:
        if meta["status"] == "ok":
            for horizon, record in data.items():
                groups[config["family"], int(horizon)].append(record)
    table = []
    for (family, horizon), data in sorted(groups.items()):
        total = {key: sum(r[key] for r in data) for key in data[0]}
        table.append({"family": family, "horizon": horizon, "n_seeds": len(data),
                      "counts": total,
                      "fraction_all": total["missed"] / total["n"],
                      "fraction_given_terminal_safe": total["missed"] / total["terminal_safe"],
                      "conditional_per_seed": seed_summary([r["missed"] / r["terminal_safe"]
                                                            for r in data if r["terminal_safe"]])})
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("baselines", "propagation", "protection", "continual",
                                        "mixture", "scenarios", "terminal"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_experiment(args.run_dir)
    func = {"baselines": summarize_baselines, "propagation": summarize_propagation,
            "protection": summarize_protection, "continual": summarize_continual,
            "mixture": summarize_mixture, "scenarios": summarize_scenarios,
            "terminal": summarize_terminal}[args.kind]
    results = {"status": dict(collections.Counter(m["status"] for _, m, _ in rows)),
               "table": func(rows)}
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
