"""Audit replicated paired timing labels and independent failure prediction."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from summarize_lewm_visited_timing import covariates, forecast, grouped_interval, shuffle_within


def heldout_effect(base, success, groups, blocks):
    if success.shape[-1]<6 or len(set(groups))<5:
        return None
    rng = np.random.default_rng(50593)
    methods = ("pre_fork","late_only","paired","permuted_pair")
    loss = {name:np.zeros(len(base)) for name in methods}
    for streams in (success,success[:,:,::-1]):
        response = (streams[:,0,4:6]-streams[:,1,4:6]).mean(1)
        paired = streams[:,:,:2].mean(2)
        late = streams[:,1,:4].mean(1)
        features = {"pre_fork":base,"late_only":np.column_stack((base,late)),
                    "paired":np.column_stack((base,paired))}
        for train,test in GroupKFold(n_splits=5).split(base,response,groups):
            for name,feature in features.items():
                model = make_pipeline(StandardScaler(),Ridge(alpha=10))
                model.fit(feature[train],response[train])
                loss[name][test] += .5*(model.predict(feature[test])-response[test])**2
            controls = []
            for _ in range(24):
                xtrain = np.column_stack((base[train],paired[shuffle_within(train,blocks,rng)]))
                xtest = np.column_stack((base[test],paired[shuffle_within(test,blocks,rng)]))
                model = make_pipeline(StandardScaler(),Ridge(alpha=10))
                model.fit(xtrain,response[train])
                controls.append((model.predict(xtest)-response[test])**2)
            loss["permuted_pair"][test] += .5*np.mean(controls,axis=0)
    return {"mse":{k:float(x.mean()) for k,x in loss.items()},"paired_lower_mse":{
            k:{"estimate":float((loss[k]-loss["paired"]).mean()),
               "episode_bootstrap95":grouped_interval(loss[k]-loss["paired"],groups,rng)}
            for k in methods if k!="paired"}}


def estimate(rows):
    if not rows:
        return None
    hits = np.stack([[r["early_repeat_hits"],r["late_repeat_hits"]] for r in rows])
    base,target,groups,blocks = covariates(rows)
    success = (hits>0).astype(float)
    n = hits.shape[-1]
    half = n//2
    step = base[:,-1,None,None]
    timing = np.where(hits>0,(hits-step)/(50-step),0)
    per_pair = success[:,0]-success[:,1]
    left,right = per_pair[:,:half],per_pair[:,half:]
    a,b = left.mean(1),right.mean(1)
    mean = per_pair.mean(1)
    rng = np.random.default_rng(69112)
    # Separate streams estimate concordance without reusing the labels being scored.
    errors = {str(k):(left[:,:k].mean(1)-b)**2 for k in range(1,half+1)}
    squared = {k:float(x.mean()) for k,x in errors.items()}
    first_positive = left[:,0]>0
    avg_positive = a>0
    reference_positive = b>0
    return {"eligible":len(rows),"nr_pairs":n,"early_success_rate":float(success[:,0].mean()),
            "late_success_rate":float(success[:,1].mean()),"paired_gain":float(mean.mean()),
            "gain_episode_bootstrap95":grouped_interval(mean,groups,rng),
            "variance_with_shared_randomness":float(np.mean(per_pair.var(axis=1,ddof=1))),
            "variance_under_independent_pairing":float(np.mean(success.var(axis=2,ddof=1).sum(axis=1))),
            "heldout_repeat_mse":squared,
            "repeat_mse_improvement95":grouped_interval(errors["1"]-errors[str(half)],groups,rng),
            "first_flag_vs_heldout_positive":[int(first_positive.sum()),int((first_positive&reference_positive).sum())],
            "mean_flag_vs_heldout_positive":[int(avg_positive.sum()),int((avg_positive&reference_positive).sum())],
            "single_prediction":forecast(base,success[:,:,0],timing[:,:,0],target,groups,blocks),
            "repeated_prediction":forecast(base,success.mean(2),timing.mean(2),target,groups,blocks),
            "intervention_prediction":heldout_effect(base,success,groups,blocks)}


def summarize(directory):
    groups = defaultdict(list)
    seeds = []
    for path in sorted(directory.glob("*/metadata.json")):
        if json.loads(path.read_bytes())["status"]!="ok":
            continue
        seed = int(path.parent.name)
        seeds.append(seed)
        config = json.loads((path.parent/"config.json").read_bytes())
        records = json.loads((path.parent/"metrics.json").read_bytes())["profiles"]
        for name,record in records.items():
            cost = record["costs"]
            if cost["early_rollout_steps"]!=cost["late_rollout_steps"] or (
                cost["early_rollout_steps"]!=config["paired_repeats"]*cost["target_rollout_steps"]):
                raise ValueError(f"Different paired budgets in {path}/{name}")
            for row in record["rows"]:
                early,late = row["early_repeat_hits"],row["late_repeat_hits"]
                if len(early)!=config["paired_repeats"] or len(late)!=len(early):
                    raise ValueError(f"Wrong repeat count in {path}/{name}")
                if not row["prefix_hit"]:
                    groups[name].append({**row,"seed":seed})
    return {"seeds":seeds,"profiles":{name:estimate(rows) for name,rows in groups.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="+",type=Path)
    args = parser.parse_args()
    print(json.dumps({folder.name:summarize(folder) for folder in args.folders},indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
