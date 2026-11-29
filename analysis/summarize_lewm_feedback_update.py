"""Summarize feedback-conditioned control with paired seed and episode uncertainty."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def resample(differences, rng):
    seeds, scenes = differences.shape
    s = rng.integers(seeds,size=(5000,seeds,1))
    e = rng.integers(scenes,size=(5000,1,scenes))
    return differences[s,e].mean(axis=(1,2))


def scores(records, method, domain):
    return np.asarray([row["methods"][method][domain]["hit"] for _,row in records])>0


def paired(records, reference, rng):
    result, old_draw = {}, None
    for domain in ("old","new"):
        differences = scores(records,"adapted_context",domain).astype(int)-scores(records,reference,domain)
        values = resample(differences,rng)
        result[domain] = {"estimate":float(differences.mean()),"interval95":np.percentile(values,[2.5,97.5]).tolist(),
                          "paired_wins":int(np.count_nonzero(differences>0)),
                          "paired_losses":int(np.count_nonzero(differences<0))}
        if domain=="old":
            old_draw = values
    return result,old_draw


def summarize(folders, reference):
    data = defaultdict(list)
    for folder in folders:
        for meta in sorted(folder.glob("*/metadata.json")):
            if json.loads(meta.read_bytes())["status"]!="ok":
                continue
            args = json.loads((meta.parent/"config.json").read_bytes())
            result = json.loads((meta.parent/"metrics.json").read_bytes())
            data[(args["task"],args.get("method_holdout",False))].append((args["seed"],result))
    output, confirmed = {}, {}
    rng = np.random.default_rng(79463)
    for (task,holdout),records in sorted(data.items()):
        records.sort(key=lambda row:row[0])
        if len({seed for seed,_ in records})!=len(records) or any(r["episodes"]!=records[0][1]["episodes"] for _,r in records):
            raise ValueError(f"Invalid pairing for {task}")
        if holdout and len(records[0][1]["episodes"])!=80:
            raise ValueError(f"Unexpected confirmation size for {task}")
        arms = sorted({arm for _,r in records for arm in r["methods"]})
        group = {"scenes":len(records[0][1]["episodes"]),"seeds":[seed for seed,_ in records],"methods":{},"paired":{}}
        output[f"{task}_{'holdout' if holdout else 'development'}"] = group
        for arm in arms:
            subset = [(seed,r) for seed,r in records if arm in r["methods"]]
            measured = {d:[r["methods"][arm][d].get("search_transitions") for _,r in subset] for d in ("old","new")}
            group["methods"][arm] = {"seeds":[seed for seed,_ in subset],
                "success":{side:int(scores(subset,arm,side).sum()) for side in ("old","new")},
                "evidence_transitions":{d:sum(r["methods"][arm][d]["evidence_transitions"] for _,r in subset)
                                        for d in ("old","new")},
                "search_transitions":{d:sum(counts) if None not in counts else None for d,counts in measured.items()}}
            if arm!="adapted_context":
                common = [(seed,r) for seed,r in subset if "adapted_context" in r["methods"]]
                if common:
                    match,draw = paired(common,arm,rng)
                    group["paired"][arm] = {"seeds":[seed for seed,_ in common],**match}
                    if holdout and reference.get(task)==arm and len(common)>=5:
                        confirmed[task] = match,draw
    if len(confirmed)==2:
        draws = np.stack([draw for _,draw in confirmed.values()]).mean(0)
        interval = np.percentile(draws,[2.5,97.5]).tolist()
        passed = interval[0]>0 and all(m["old"]["estimate"]>0 and m["new"]["interval95"][0]>-.05
                                       for m,_ in confirmed.values())
        output["method_gate"] = {"reference":reference,"equal_task_old_95":interval,"passed":bool(passed)}
    return output


def select_replay(results):
    replay_arms = ("mir","slow_mir","er","slow_er")
    selected = {}
    for task in ("pusht","reacher"):
        result = results.get(f"{task}_development")
        if result is None or result["seeds"]!=[4711,4721] or result["scenes"]!=48:
            raise ValueError(f"The E22 development matrix is incomplete for {task}")
        methods = result["methods"]
        if any(arm not in methods or methods[arm]["seeds"]!=result["seeds"] for arm in replay_arms):
            raise ValueError(f"Replay arms do not share both seeds for {task}")
        reference = max(replay_arms,key=lambda arm:(min(methods[arm]["success"].values()),
                                                  sum(methods[arm]["success"].values())))
        delta = result["paired"][reference]
        selected[task] = {"reference":reference,"old":delta["old"],"new":delta["new"],
                         "point_gate":delta["old"]["estimate"]>0 and delta["new"]["estimate"]>=-.05,
                         "frozen_context":result["paired"]["frozen_context"]}
    return selected


def audit_prespecified(folders, frozen):
    completed = defaultdict(list)
    for folder in folders:
        for record in sorted(folder.glob("*/config.json")):
            spec = json.loads(record.read_bytes())
            if not spec.get("method_holdout"):
                continue
            task,seed = spec["task"],spec["seed"]
            if task not in frozen["reference"] or seed not in frozen["seeds"]:
                raise ValueError(f"Unregistered task or seed in {record}")
            reference = frozen["reference"][task]
            if spec["arms"]!=[reference,"frozen_context",frozen["method"]]:
                raise ValueError(f"Different prespecified model comparison in {record}")
            for key in ("manifest_sha256","samples","rounds","parallel","match_context_cost"):
                if spec[key]!=frozen[key]:
                    raise ValueError(f"Changed {key} in {record}")
            if hashlib.sha256((folder/"plan.md").read_bytes()).hexdigest()!=frozen["plan_sha256"]:
                raise ValueError(f"Changed confirmation plan in {folder}")
            meta = json.loads((record.parent/"metadata.json").read_bytes())
            for code,name in (("lewm_feedback_conditioned_update.py","evaluation_entry_sha256"),
                              ("lewm_visited_timing.py","partition_helper_sha256")):
                if meta["sources"][code]!=frozen[name]:
                    raise ValueError(f"Different frozen source in {record}")
            if meta["status"]=="ok":
                completed[task].append(seed)
    if any(len(x)!=len(set(x)) for x in completed.values()):
        raise ValueError("A formal seed was counted twice")
    return {task:sorted(completed[task]) for task in frozen["reference"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="+",type=Path)
    parser.add_argument("--reference",action="append",default=[])
    parser.add_argument("--select-replay",action="store_true")
    parser.add_argument("--prespecification",type=Path)
    args = parser.parse_args()
    reference = dict(item.split("=",1) for item in args.reference)
    frozen = json.loads(args.prespecification.read_bytes()) if args.prespecification else None
    if frozen is not None and reference:
        parser.error("Use the prespecified references or --reference, not both")
    if frozen is not None:
        reference = frozen["reference"]
        verified = audit_prespecified(args.folders,frozen)
    result = summarize(args.folders,reference)
    if frozen is not None:
        result["prespecified_seed_audit"] = verified
    if args.select_replay:
        result["development_selection"] = select_replay(result)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
