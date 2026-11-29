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


def branch_choices(observed):
    out = []
    for row in observed:
        branches = row["branches"]
        times = np.asarray(branches["hit"])
        indices = np.arange(len(times))
        chosen = {method:times[indices,choices] for method,choices in branches["selected_candidate"].items()}
        a,b = chosen["conditional"],chosen["terminal"]
        both = (a>0)&(b>0)
        out.append({"anchors":len(times),"with_witness":int((times>0).any(-1).sum()),
                    "different_witness_times":branches["multiple_witness_times"],
                    "labeling_seconds":branches["labeling_seconds"],"env_steps":branches["env_steps"],
                    "active_correction_rows":sum(branches.get("correction_rows",[True]*len(times))),
                    "selected_witnesses":{name:int((value>0).sum()) for name,value in chosen.items()},
                    "conditional_earlier_than_terminal":int((both&(a<b)).sum()),
                    "conditional_later_than_terminal":int((both&(a>b)).sum()),
                    "common_witness":int(both.sum())})
    return out


def summarize_history(observed, config):
    result = {"task":config["task"],"profile":config["profile"],"seeds":len(observed),
              "scenes":len(observed[0]["episodes"]),"seconds":[row["seconds"] for row in observed],
              "methods":{},"history_vs_single":{},"feedback_conditional_vs_mir":{},"feedback_conditional_vs_terminal":{}}
    rng = np.random.default_rng(69021)
    for method in observed[0]["methods"]["single"]:
        masks = {mode:{name:np.asarray([row["methods"][mode][method][f"{name}_hit"] for row in observed])>0
                       for name in ("old","new")} for mode in ("single","feedback")}
        result["methods"][method] = {mode:{name:int(hit.sum()) for name,hit in domains.items()}
                                     for mode,domains in masks.items()}
        deltas = {domain:masks["feedback"][domain].astype(int)-masks["single"][domain] for domain in ("old","new")}
        result["history_vs_single"][method] = {domain:{"estimate":float(d.mean()),
                                                       "bootstrap95":interval(d,np.ones_like(d,dtype=bool),rng)}
                                                for domain,d in deltas.items()}
    for baseline in ("mir","terminal"):
        for domain in ("old","new"):
            hits = {m:np.asarray([r["methods"]["feedback"][m][f"{domain}_hit"] for r in observed])>0
                    for m in (baseline,"conditional")}
            delta = hits["conditional"].astype(int)-hits[baseline]
            result[f"feedback_conditional_vs_{baseline}"][domain] = {"estimate":float(delta.mean()),
                                                   "bootstrap95":interval(delta,np.ones_like(delta,dtype=bool),rng)}
    return result


def summarize_timing(observed, config):
    rng = np.random.default_rng(69021)
    result = {"task":config["task"],"profile":config["profile"],"seeds":len(observed),"timing":{}}
    for profile in observed[0]["timing"]:
        rows = [r["timing"][profile] for r in observed]
        hit = {m:np.asarray([r[m]["hit"] for r in rows]) for m in ("early","late")}
        early = hit["early"]>0
        late = hit["late"]>0
        delta = early.astype(int)-late
        joint_hit = early&late
        hit_time_delta = (hit["early"]-hit["late"])[joint_hit]
        result["timing"][profile] = {"executions":delta.size,"estimate":float(delta.mean()),
                         "bootstrap95":interval(delta,np.ones_like(delta,dtype=bool),rng),
                         "paired_wins":int((delta>0).sum()),"paired_losses":int((delta<0).sum()),
                         "success":{m:int((x>0).sum()) for m,x in hit.items()},
                         "both_success":int(joint_hit.sum()),
                         "either_success":int((early|late).sum()),
                         "oracle_max_gain_over_best_fixed":int(min((delta>0).sum(),(delta<0).sum())),
                         "median_early_minus_late_hit_step":float(np.median(hit_time_delta)) if len(hit_time_delta) else None,
                         "realized_rollout_steps":{m:sum(r[m]["rollout_steps"] for r in rows) for m in hit},
                         "additional_cap_per_scene":rows[0]["additional_cap_per_scene"]}
    return result


def summarize(folder):
    observed = []
    for log in sorted(folder.glob("*/metadata.json")):
        meta = json.loads(log.read_bytes())
        if meta["status"]=="ok":
            observed.append(json.loads((log.parent/"metrics.json").read_bytes()))
    if not observed:
        return None
    example=observed[0]
    config=json.loads(next(folder.glob("*/config.json")).read_bytes())
    if "groups" in example:
        return {"task":config["task"],"seeds":len(observed),"groups":{
            name:{key:sum(r["groups"][name][key] for r in observed)
                  for key,value in row.items() if isinstance(value,int)}
            for name,row in example["groups"].items()}}
    if any(row["episodes"]!=example["episodes"] for row in observed):
        raise ValueError("Scene order changes between paired runs")
    if "timing" in example:
        return summarize_timing(observed,config)
    if "feedback" in example["methods"]:
        return summarize_history(observed,config)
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
              "seeds":len(observed),"branches":branch_choices(observed),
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
    achieved = {method:np.array([groups[domain]["all"]["success"] for domain in ("old","new")])
                for method,groups in result["methods"].items()}
    result["pareto_front"] = [method for method,value in achieved.items()
                              if not any(np.all(other>=value) and np.any(other>value) for other in achieved.values())]
    rng=np.random.default_rng(69021)
    for baseline in (m for m in ("mir","terminal","er","full_mir") if m in masks):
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
