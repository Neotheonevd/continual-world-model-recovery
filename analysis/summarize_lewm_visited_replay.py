"""Summarize the paired validation results of the visited-state replay pilot."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from summarize_lewm_visited_timing import grouped_interval


SCHEMES = ("mir","uniform","success","intervention")


def summarize(folders):
    tasks = defaultdict(list)
    for folder in folders:
        for record in sorted(folder.glob("*/metadata.json")):
            if json.loads(record.read_bytes())["status"]!="ok":
                continue
            config = json.loads((record.parent/"config.json").read_bytes())
            metrics = json.loads((record.parent/"metrics.json").read_bytes())
            tasks[config["task"]].append((config["seed"],metrics))
    output = {}
    for task,records in tasks.items():
        seeds, runs = zip(*sorted(records,key=lambda pair:pair[0]),strict=True)
        if len(seeds)!=len(set(seeds)) or any(run["episodes"]!=runs[0]["episodes"] for run in runs):
            raise ValueError(f"Mismatched or repeated validation runs for {task}")
        groups = np.tile(runs[0]["episodes"],len(runs))
        rng = np.random.default_rng(68123)
        counts = {}
        paired = {}
        for domain in ("old","new"):
            outcomes = {m:np.concatenate([np.asarray(r["methods"][m][domain])>0 for r in runs]) for m in SCHEMES}
            counts[domain] = {m:int(hits.sum()) for m,hits in outcomes.items()}
            paired[domain] = {}
            for name in SCHEMES[:-1]:
                delta = outcomes["intervention"].astype(int)-outcomes[name]
                paired[domain][name] = {"estimate":float(delta.mean()),
                    "episode_bootstrap95":grouped_interval(delta,groups,rng),
                    "wins":int(np.count_nonzero(delta>0)),"losses":int(np.count_nonzero(delta<0))}
        output[task] = {"seeds":seeds,"executions_per_domain":len(groups),"success":counts,
                        "intervention_minus_control":paired,"support":[r["support"] for r in runs],
                        "label_seconds":[r["label_seconds"] for r in runs],
                        "costs":[r["labels"]["costs"] for r in runs],
                        "sampled":[{m:r["methods"][m]["sampled"] for m in SCHEMES} for r in runs]}
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders",type=Path,nargs="+")
    opts = cli.parse_args()
    print(json.dumps(summarize(opts.folders),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
