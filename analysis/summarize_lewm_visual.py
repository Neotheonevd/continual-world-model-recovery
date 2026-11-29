"""Summarize paired LeWM continual control runs, retaining seed and episode clusters."""

import argparse
import json
from pathlib import Path

import numpy as np


def interval(delta, eligible, rng):
    trials, scenes = delta.shape
    seed_draws = rng.integers(trials,size=(4096,trials,1))
    scene_draws = rng.integers(scenes,size=(4096,1,scenes))
    indicators = eligible[seed_draws,scene_draws]
    count = indicators.sum(axis=(1,2))
    values = (delta[seed_draws,scene_draws]*indicators).sum(axis=(1,2))
    valid = count>0
    return np.quantile(values[valid]/count[valid],[.025,.975]).tolist() if valid.any() else []


def summarize(folder):
    observed = []
    for log in sorted(folder.glob("*/metadata.json")):
        meta = json.loads(log.read_bytes())
        if meta["status"]=="ok":
            observed.append(json.loads((log.parent/"metrics.json").read_bytes()))
    if not observed:
        return None
    example=observed[0]
    if any(row["episodes"]!=example["episodes"] for row in observed):
        raise ValueError("Scene order changes between paired runs")
    config=json.loads(next(folder.glob("*/config.json")).read_bytes())
    masks = {method:{domain:np.asarray([row["methods"][method][f"{domain}_hit"] for row in observed])
                     for domain in ("old","new")} for method in example["methods"]}
    domain_profile = {"old":"nominal", "new":config["profile"]}
    group_masks = {domain:{"all":np.ones(len(example["episodes"]),dtype=bool)} for domain in domain_profile}
    for domain, profile in domain_profile.items():
        marks = np.asarray(example["recorded_witness_steps"])[:,example["profiles"].index(profile)]
        group_masks[domain]["source_witness"]=(marks>0)&(marks<=50)
        strata=np.asarray(example["stratum"])
        for label in np.unique(strata):
            group_masks[domain][f"stratum_{label}"]=strata==label
    result = {"task":config["task"],"profile":config["profile"],"scenes":len(example["episodes"]),
              "seeds":len(observed),"branches":[row["branches"]["multiple_witness_times"] for row in observed],
              "seconds":[row["seconds"] for row in observed],"methods":{},"paired":{}}
    for method,outcomes in masks.items():
        by_domain={}
        for domain,hits in outcomes.items():
            by_domain[domain]={mask:{"success":int((hits[:,use]>0).sum()),"executions":hits[:,use].size}
                               for mask,use in group_masks[domain].items()}
            by_domain[domain]["first_hit_counts"]={str(budget):int(((hits>0)&(hits<=budget)).sum())
                                                  for budget in (25,35,50)}
        success_before = masks["frozen"]["old"]>0
        success_after = outcomes["old"]>0
        result["methods"][method]={**by_domain,"old_lost":int((success_before&~success_after).sum()),
                                   "old_recovered":int((~success_before&success_after).sum()),
                                   "new_mse":[row["methods"][method]["new_mse"] for row in observed],
                                   "training_seconds":[row["methods"][method]["training_seconds"] for row in observed]}
    rng=np.random.default_rng(69021)
    for baseline in ("mir","terminal"):
        outputs={}
        for domain in domain_profile:
            a=masks["conditional"][domain]>0
            b=masks[baseline][domain]>0
            delta=a.astype(int)-b.astype(int)
            outputs[domain]={}
            for mask in ("all","source_witness"):
                eligible=np.broadcast_to(group_masks[domain][mask],delta.shape)
                if eligible.any():
                    outputs[domain][mask]={"estimate":float(delta[eligible].mean()),
                                           "bootstrap95":interval(delta,eligible,rng),
                                           "paired_wins":int((delta[eligible]>0).sum()),
                                           "paired_losses":int((delta[eligible]<0).sum())}
        result["paired"][f"conditional_vs_{baseline}"]=outputs
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    args=p.parse_args()
    print(json.dumps({folder.name:summarize(folder) for folder in args.folders},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
