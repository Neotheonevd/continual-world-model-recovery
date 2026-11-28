"""Aggregate the fresh factorial horizon check by paired data stream."""

import json
from pathlib import Path

from summarize import read_experiment, seed_summary


ROOT = Path(__file__).resolve().parents[1]


def main():
    datasets = {}
    for horizon in (6, 12):
        folder = ROOT / "runs" / f"C15-adaptive-H{horizon}"
        datasets[horizon] = {(cfg["family"], cfg["seed"]): d for cfg, m, d in read_experiment(folder)
                             if m["status"] == "ok"}
    results = []
    for family in ("cartpole", "inverted_pendulum"):
        seeds = sorted({s for horizon in datasets.values() for f, s in horizon if f == family})
        per_horizon = {}
        tables = {}
        for horizon in (6, 12):
            trials = {seed: datasets[horizon][family, seed] for seed in seeds
                      if (family, seed) in datasets[horizon]}
            per_horizon[horizon] = trials
            if not trials:
                continue
            metrics = {}
            for method in next(iter(trials.values()))["methods"]:
                y = [trial["methods"][method] for trial in trials.values()]
                metrics[method] = {key: seed_summary([row[key] for row in y])
                                   for key in ("mpc_final", "new_mse")}
                metrics[method]["terminal_contrast"] = seed_summary([
                    trial["methods"][method]["mpc_final"] - trial["methods"]["propagate"]["mpc_final"]
                    for trial in trials.values()])
            rates = [r for d in trials.values() for r in d["miss_rates"] if r is not None]
            tables[horizon] = {"summary": metrics, "historical_miss_rates": rates,
                               "fraction_selecting_trajectory": sum(r > 0.10 for r in rates) / len(rates)}

        def diff(h, seed):
            result = per_horizon[h][seed]["methods"]
            return result["viability"]["mpc_final"] - result["propagate"]["mpc_final"]

        paired = sorted(set(per_horizon[6]) & set(per_horizon[12]))
        results.append({"family": family, "horizons": tables,
                        "interaction_h12_minus_h6": seed_summary([diff(12, seed) - diff(6, seed)
                                                                 for seed in paired])})
    common = sorted({s for _, s in datasets[6]} & {s for _, s in datasets[12]})
    pooled = {}
    families = ("cartpole", "inverted_pendulum")
    for control in ("propagate", "viability"):
        values = []
        for seed in common:
            cells = [datasets[h].get((f, seed)) for f in families for h in (6, 12)]
            if all(cells):
                diff = [d["methods"]["adaptive"]["mpc_final"] - d["methods"][control]["mpc_final"]
                        for d in cells]
                values.append(sum(diff) / len(diff))
        pooled[control] = seed_summary(values)
    (ROOT / "analysis" / "adaptive_horizon.json").write_text(
        json.dumps({"families": results, "adaptive_minus_fixed_pooled": pooled},
                   indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
