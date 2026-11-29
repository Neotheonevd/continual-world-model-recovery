"""Report paired outcomes and grouped prediction checks for E12."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def log_loss_each(label, prediction):
    probability = np.clip(prediction, 1e-7, 1-1e-7)
    return -np.where(label, np.log(probability), np.log1p(-probability))


def shuffle_within(index, blocks, rng):
    order = index.copy()
    for block in np.unique(blocks[index]):
        members = np.flatnonzero(blocks[index]==block)
        order[members] = rng.permutation(order[members])
    return order


def grouped_interval(effect, groups, rng):
    if not len(effect):
        return None
    locations = [np.flatnonzero(groups==group) for group in np.unique(groups)]
    totals = np.array([effect[loc].sum() for loc in locations])
    sizes = np.array([len(loc) for loc in locations])
    draw = rng.integers(len(locations),size=(2000,len(locations)))
    return np.percentile(totals[draw].sum(-1)/sizes[draw].sum(-1),[2.5,97.5]).tolist()


def forecast(base, ends, times, target, grouped, blocks):
    rng = np.random.default_rng(69112)
    if len(set(grouped))<5 or len(set(target))<2:
        return None
    augmented = np.column_stack((ends,times))
    labels = ("baseline","paired_endpoints","paired_timing")
    losses = {name:np.empty(len(target)) for name in (*labels,"shuffled_timing")}
    for train,test in GroupKFold(n_splits=5).split(base,target,grouped):
        if len(set(target[train]))<2:
            return None
        for name,feature in zip(labels,(base,np.column_stack((base,ends)),np.column_stack((base,augmented))),strict=True):
            model = make_pipeline(StandardScaler(),LogisticRegression())
            model.fit(feature[train],target[train])
            losses[name][test] = log_loss_each(target[test],model.predict_proba(feature[test])[:,1])
        controls = []
        for _ in range(24):
            xtrain = np.column_stack((base[train],augmented[shuffle_within(train,blocks,rng)]))
            xtest = np.column_stack((base[test],augmented[shuffle_within(test,blocks,rng)]))
            model = make_pipeline(StandardScaler(),LogisticRegression())
            model.fit(xtrain,target[train])
            controls.append(log_loss_each(target[test],model.predict_proba(xtest)[:,1]))
        losses["shuffled_timing"][test] = np.mean(controls,axis=0)
    comparisons = {}
    for name in ("baseline","paired_endpoints","shuffled_timing"):
        improvement = losses[name]-losses["paired_timing"]
        comparisons[name] = {"lower_log_loss_by":float(improvement.mean()),
                             "episode_bootstrap95":grouped_interval(improvement,grouped,rng)}
    return {"mean_log_loss":{k:float(v.mean()) for k,v in losses.items()},"timing_improvement":comparisons}


def covariates(rows):
    groups = np.array([r["episode"] for r in rows])
    blocks = np.array([f'{r["seed"]}_{r["tick"]}' for r in rows])
    target = np.array([r["target_hit"]==0 for r in rows],dtype=int)
    base = np.array([[r["prior_error"],r["old_margin"],r["goal_distance"],r["terminal_hit"]>0,r["tick"]]
                     for r in rows]).reshape(-1,5)
    return base,target,groups,blocks


def predict(rows):
    base,target,grouped,blocks = covariates(rows)
    hits = np.array([[r[f"{arm}_hit"] for arm in ("early","late")] for r in rows]).reshape(-1,2)
    tick = base[:,-1:]
    times = np.where(hits>0,(hits-tick)/(50-tick),0)
    ends = (hits>0).astype(float)
    return forecast(base,ends,times,target,grouped,blocks)


def paired(rows):
    early = np.array([r["early_hit"]>0 for r in rows],dtype=bool)
    late = np.array([r["late_hit"]>0 for r in rows],dtype=bool)
    return {"eligible":len(rows),"early_only":int(np.count_nonzero(early&~late)),
            "late_only":int(np.count_nonzero(late&~early))}


def summarize(folder):
    by_profile = defaultdict(list)
    costs = defaultdict(list)
    seeds = []
    for meta in sorted(folder.glob("*/metadata.json")):
        if json.loads(meta.read_bytes())["status"]!="ok":
            continue
        seed = int(meta.parent.name)
        seeds.append(seed)
        raw = json.loads((meta.parent/"metrics.json").read_bytes())
        for profile,record in raw["profiles"].items():
            budget = [record["costs"][f"{arm}_rollout_steps"] for arm in ("early","late","target")]
            if len(set(budget))!=1:
                raise ValueError(f"Unmatched search counts in {folder}/{seed}/{profile}")
            for row in record["rows"]:
                if row["prefix_hit"] and any(row[f"{a}_hit"]!=row["prefix_hit"] for a in ("early","late","target")):
                    raise ValueError(f"Replaying the prefix changed completion in {folder}/{seed}/{profile}")
            by_profile[profile].extend({**row,"seed":seed} for row in record["rows"])
            costs[profile].append(record["costs"])
    result = {"seeds":seeds,"profiles":{}}
    for profile,rows in by_profile.items():
        remaining = [r for r in rows if r["prefix_hit"]==0]
        late_failure = {i for i,r in enumerate(remaining) if r["early_hit"] and not r["late_hit"]}
        repeat_failure = {i for i,r in enumerate(remaining) if r["early_hit"] and not r["target_hit"]}
        result["profiles"][profile] = {
            "assigned":len(rows),**paired(remaining),"episodes":len({r["episode"] for r in remaining}),
            "success":{arm:sum(r[f"{arm}_hit"]>0 for r in remaining) for arm in ("early","late","target","terminal")},
            "by_tick":{str(t):paired([r for r in remaining if r["tick"]==t]) for t in (5,10,15,20)},
            "same_delay_seed_disagreement":sum((r["late_hit"]>0)!=(r["target_hit"]>0) for r in remaining),
            "intervention_label_repeat":{"original":len(late_failure),"repeat":len(repeat_failure),
                                         "both":len(late_failure&repeat_failure)},
            "costs":{k:sum(row[k] for row in costs[profile]) for k in costs[profile][0]},
            "prediction":predict(remaining),
        }
    return result


def compare_delays(short, long):
    completed = sorted(long.glob("*/metrics.json"))
    summaries = {}
    for delayed_path in completed:
        seed = delayed_path.parent.name
        short_path = short/seed/"metrics.json"
        records = [json.loads(p.read_bytes())["profiles"] for p in (short_path,delayed_path)]
        by_profile = {}
        for name,reference in records[0].items():
            delayed = records[1][name]
            if reference["costs"]["early_rollout_steps"]!=delayed["costs"]["late_rollout_steps"]:
                raise ValueError(f"The delay comparison changed the search budget for {long}/{name}")
            early,brief,extended = [],[],[]
            groups = []
            first = sorted(reference["rows"],key=lambda r:r["episode"])
            second = sorted(delayed["rows"],key=lambda r:r["episode"])
            for a,b in zip(first,second,strict=True):
                if any(a[k]!=b[k] for k in ("episode","tick","prefix_hit","early_hit")):
                    raise ValueError(f"The shared roll-in or early continuation changed for {long}/{name}")
                if not a["prefix_hit"]:
                    groups.append(a["episode"])
                    early.append(a["early_hit"]>0)
                    brief.append(a["late_hit"]>0)
                    extended.append(b["late_hit"]>0)
            delta = np.array(brief,dtype=int)-np.array(extended,dtype=int)
            immediate = np.array(early,dtype=bool)
            risk5 = immediate&~np.array(brief,dtype=bool)
            risk15 = immediate&~np.array(extended,dtype=bool)
            by_profile[name] = {"eligible":len(delta),"success":{"early":sum(early),
                "delay_5":sum(brief),"delay_15":sum(extended)},"delay_5_only":int((delta>0).sum()),
                "delay_15_only":int((delta<0).sum()),"intervention_labels":{
                    "delay_5":int(risk5.sum()),"delay_15":int(risk15.sum()),"both":int((risk5&risk15).sum())},
                "delay_5_minus_15_bootstrap95":
                    grouped_interval(delta,np.array(groups),np.random.default_rng(68131))}
        summaries[seed] = by_profile
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="*",type=Path)
    parser.add_argument("--delay-comparison",action="append",nargs=2,type=Path,default=[])
    args = parser.parse_args()
    if not args.folders and not args.delay_comparison:
        parser.error("Supply timing runs or --delay-comparison SHORT LONG")
    output = {name.name:summarize(name) for name in args.folders}
    for short,long in args.delay_comparison:
        output[long.name] = compare_delays(short,long)
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
