"""Summarize paired, physically labeled recovery experiments from raw run records."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import median


ROOT = Path(__file__).resolve().parents[1]


def records(name):
    path = ROOT/"runs"/name
    results = []
    for f in sorted(path.glob("*/metrics.json")):
        metadata = json.loads(f.with_name("metadata.json").read_text())
        if metadata["status"] == "ok":
            results.append(json.loads(f.read_text()))
    return results


def visual(rows, domains):
    results = {}
    for domain in domains:
        counts = defaultdict(Counter)
        hist = defaultdict(list)
        for run in rows:
            fits = run["methods"]
            frozen = fits.get("frozen",{}).get(domain,{}).get("success")
            for name, val in fits.items():
                obs = val if domain=="shifted" else val[domain]
                metric = counts[name]
                metric["total"] += len(obs["success"])
                metric["success"] += sum(obs["success"])
                metric["correct_archive_pairs"] += val.get("correct_pairs",0)
                metric["premise_violations"] += obs["projection_errors"]
                for i,(t,trace) in enumerate(zip(obs["first_impossible"],obs["traces"],strict=True)):
                    if t is not None and t<trace[-1][0]:
                        metric["certified_before_end"] += 1
                        hist[name].append(t)
                        if frozen is not None and frozen[i]:
                            metric["early_loss_on_frozen_success"] += 1
                    if frozen is not None and frozen[i]:
                        metric["frozen_success_count"] += 1
                    if not obs["success"][i] and t is None:
                        metric["failed_unclassified_by_bound"] += 1
        results[domain] = {name:{**raw,"first_certificate_steps":sorted(hist[name])} for name,raw in counts.items()}
    return {"seeds":len(rows),"domains":results,"wall_seconds":sum(x["seconds"] for x in rows),
            "archive_pairs":sum(x.get("pairs",0) for x in rows)}


def suite(rows):
    totals = defaultdict(lambda: defaultdict(Counter))
    profiles = {}
    for run in rows:
        for budget in map(str,run["budgets"]):
            for profile, scenes in run["profiles"].items():
                c = Counter()
                for scene in scenes:
                    label = scene["initial_labels"][budget]
                    c[f"initial_{label}"] += 1
                    if "initial_folded_labels" in scene:
                        c["initial_new_certificate"] += int(label=="impossible" and
                                                            scene["initial_folded_labels"][budget]!="impossible")
                    for branch, item in scene["branches"].items():
                        if label=="witnessed":
                            c[f"{branch}_{item['labels'][budget]}"] += 1
                            if "folded_labels" in item:
                                c[f"{branch}_new_certificate"] += int(item["labels"][budget]=="impossible"
                                                                     and item["folded_labels"][budget]!="impossible")
                totals[budget][profile].update(c)
    for budget,data in totals.items():
        merged = Counter()
        for row in data.values():
            merged.update(row)
        profiles[budget] = {"all_profiles":dict(merged),"cells":{key:dict(val) for key,val in data.items()}}
    return {"seeds":len(rows),"scenes":sum(len(x["scenes"]) for x in rows),
            "profiles":len(rows[0]["profiles"]),"wall_seconds":sum(x["seconds"] for x in rows),"budgets":profiles}


def actor(rows):
    report = {"seeds":len(rows),"wall_seconds":sum(x["seconds"] for x in rows),"domains":{}}
    for domain in ("old","new"):
        counts = defaultdict(Counter)
        times = defaultdict(list)
        for run in rows:
            reference = run["methods"]["old"][domain]["success"]
            for method, val in run["methods"].items():
                o = val[domain]
                c = counts[method]
                n = len(o["success"])
                c["total"] += n
                c["success"] += sum(o["success"])
                c["initially_feasible"] += sum(o["initially_feasible"])
                for t,d,ref in zip(o["first_irreversible"],o["death_step"],reference,strict=True):
                    if t>=0:
                        c["certified_loss"] += 1
                        c["loss_at_least_two_steps_before_death"] += d-t>=2
                        c["loss_on_frozen_success"] += ref
                        times[method].append(t)
                c["frozen_success_count"] += sum(reference)
        report["domains"][domain] = {
            method:{**raw,"median_first_loss_step":median(times[method]) if times[method] else None}
            for method,raw in counts.items()}
    return report


def paired_interval(differences):
    rng = random.Random(125507)
    n = len(differences)
    resample = sorted(sum(rng.choices(differences,k=n))/n for _ in range(10000))
    return {"mean":sum(differences)/n,"percentile_95":[resample[250],resample[9749]],"per_seed":differences}


def memory_actor(rows):
    report = actor(rows)
    comparisons = {}
    for baseline in ("mir","mir_hard_sampling","mir_distill","mir_frontier_recovery"):
        outcomes = {}
        for d in ("old","new"):
            changes = defaultdict(list)
            for r in rows:
                a = r["methods"]["mir_frontier_sampling"][d]
                b = r["methods"][baseline][d]
                n = len(a["success"])
                assert n == len(b["success"])
                changes["success"].append((sum(a["success"])-sum(b["success"]))/n)
                x = sum(t>=0 for t in a["first_irreversible"])
                y = sum(t>=0 for t in b["first_irreversible"])
                changes["certified_loss"].append((x-y)/n)
            outcomes[d] = {k:paired_interval(v) for k,v in changes.items()}
        comparisons[f"certified_buffer_minus_{baseline}"] = outcomes
    report["paired"] = comparisons
    return report


def main():
    report = {}
    jobs = {
        "S18-tworoom-certificate":lambda rows:visual(rows,("shifted",)),
        "S19-tworoom-recovery-update":lambda rows:visual(rows,("old","new")),
        "S20b-tworoom-suite":suite,
        "S21-cartpole-actor-recovery":actor,
        "S22-planner":lambda rows:visual(rows,("old","new")),
        "S22-away":lambda rows:visual(rows,("old","new")),
        "S23-cartpole-scarce-memory":memory_actor,
        "S24-cartpole-memory-confirm":memory_actor,
        "S25-tworoom-directed":suite,
        "S26-tworoom-visual-replay":lambda rows:visual(rows,("old","new")),
    }
    for name, summarize in jobs.items():
        data = records(name)
        if data:
            report[name] = summarize(data)
    result = ROOT/"analysis"/"recovery_suite.json"
    result.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
