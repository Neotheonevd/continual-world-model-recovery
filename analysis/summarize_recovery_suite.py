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


def compare_actors(rows,candidate,baseline):
    outcomes = {}
    for d in ("old","new"):
        changes = defaultdict(list)
        for r in rows:
            a = r["methods"][candidate][d]
            b = r["methods"][baseline][d]
            n = len(a["success"])
            assert n == len(b["success"])
            changes["success"].append((sum(a["success"])-sum(b["success"]))/n)
            x = sum(t>=0 for t in a["first_irreversible"])
            y = sum(t>=0 for t in b["first_irreversible"])
            changes["certified_loss"].append((x-y)/n)
        outcomes[d] = {k:paired_interval(v) for k,v in changes.items()}
    return outcomes


def memory_actor(rows):
    report = actor(rows)
    comparisons = {}
    candidate="mir_frontier_sampling"
    pairs=[(candidate,method) for method in ("mir","mir_hard_sampling","mir_distill","mir_frontier_recovery")]
    if "mir_frontier_distill" in rows[0]["methods"]:
        pairs.extend(("mir_frontier_distill",method) for method in ("mir_distill","mir_hard_distill"))
    for candidate,baseline in pairs:
        tag="certified_buffer" if candidate=="mir_frontier_sampling" else candidate
        comparisons[f"{tag}_minus_{baseline}"] = compare_actors(rows,candidate,baseline)
    report["paired"] = comparisons
    return report


def policy_actor(rows):
    report=actor(rows)
    pairs=(("critical_distill","uniform_distill"),("critical","uniform"),("critical","uncertain"))
    report["paired"]={f"{a}_minus_{b}":compare_actors(rows,a,b) for a,b in pairs}
    return report


def timing_on_shared_failures(rows,pairs):
    output={}
    for first,second in pairs:
        times=[]
        for r in rows:
            a,b=(r["methods"][name]["old"] for name in (first,second))
            assert a["initially_feasible"]==b["initially_feasible"]
            for eligible,sa,sb,ta,tb in zip(a["initially_feasible"],a["success"],b["success"],
                                           a["first_irreversible"],b["first_irreversible"],strict=True):
                if eligible and not (sa or sb):
                    assert min(ta,tb)>0
                    times.append(ta-tb)
        differences=[d for d in times if d!=0]
        output[f"{first}_vs_{second}"]={"shared_failures":len(times),"different_first_loss":len(differences),
                                        "first_controller_earlier":sum(d<0 for d in times),
                                        "second_controller_earlier":sum(d>0 for d in times),
                                        "median_absolute_gap_when_different":median(map(abs,differences)) if differences else None}
    return output


def sweep(rows):
    cells=defaultdict(lambda:defaultdict(Counter))
    deadline_totals=defaultdict(lambda:defaultdict(Counter))
    seeds=[]
    for run in rows:
        assert len(run["cells"])==12 and all(len(v["deadlines"])==5 for v in run["cells"].values())
        by_regime=defaultdict(lambda:defaultdict(Counter))
        for profile, content in run["cells"].items():
            regime="nominal" if profile=="rotation-0_speed-1" else "shifted"
            for deadline, methods in content["deadlines"].items():
                cap=int(deadline)
                base=methods["frozen"]["success"]
                for name, r in methods.items():
                    for i,(success,t,reference,witness) in enumerate(zip(r["success"],r["first_impossible"],base,
                                                                         content["witness_lengths"],strict=True)):
                        if success and t is not None:
                            raise AssertionError(f"{profile} {deadline} {name} {i}")
                        early = t is not None and t < cap
                        eligible = witness is not None and witness <= cap
                        for c in (cells[f"{profile}/{deadline}"][name],deadline_totals[deadline][name]):
                            c["count"] += 1
                            c["witness"] += int(eligible)
                            c["success"] += success
                            c["success_witnessed"] += int(success and eligible)
                            c["failure_without_certificate"] += int(not success and t is None)
                            c["early_certificate"] += int(early)
                            c["early_certificate_on_frozen_success"] += int(early and reference)
                            c["frozen_success"] += reference
                            if early:
                                c["sum_certificate_lead_steps"] += cap-t
                        if eligible:
                            q=by_regime[regime][name]
                            q["cases"]+=1
                            q["success"]+=success
                            q["early_loss"]+=int(early)
                            if early:
                                q["lower_certificate_lead_fraction"]+=(cap-t)/cap
        seeds.append(by_regime)
    matched=0
    different_early=0
    nonzero_matched=0
    nonzero_different_early=0
    for fits in cells.values():
        sampled=[v for k,v in fits.items() if k!="frozen"]
        for i,a in enumerate(sampled):
            for b in sampled[:i]:
                if a["success"]==b["success"]:
                    matched+=1
                    different=a["early_certificate"]!=b["early_certificate"]
                    different_early+=different
                    if a["success"]>0:
                        nonzero_matched+=1
                        nonzero_different_early+=different
    paired={}
    if len(seeds)>1:
        for regime in ("nominal","shifted"):
            paired[regime]={}
            for method in ("ft","er","mir","ewc"):
                outcomes={}
                for m in ("success","early_loss","lower_certificate_lead_fraction"):
                    gaps=[]
                    for seed in seeds:
                        control=seed[regime]["frozen"]
                        updated=seed[regime][method]
                        if control["cases"] and updated["cases"]:
                            gaps.append(updated[m]/updated["cases"]-control[m]/control["cases"])
                    if len(gaps)>1:
                        outcomes[m]=paired_interval(gaps)
                paired[regime][method]=outcomes
    return {"seeds":len(rows),"wall_seconds":sum(x["seconds"] for x in rows),"cells":cells,"paired_within_seed":paired,
            "deadlines":deadline_totals,"equal_success_comparisons":matched,
            "equal_success_different_early_certificates":different_early,
            "nonzero_equal_success_comparisons":nonzero_matched,
            "nonzero_equal_success_different_early_certificates":nonzero_different_early}


def interval_audit(rows):
    results={}
    for domain in ("old","new"):
        output={}
        for method in rows[0]["methods"]:
            totals=defaultdict(Counter)
            for source in rows:
                branch=source["methods"][method][domain]
                n=len(branch["verified_closed"])
                for t,closed,opened in zip(branch["steps"],zip(*branch["verified_closed"],strict=True),
                                           zip(*branch["verified_still_open"],strict=True),strict=True):
                    totals[t].update({"closed":sum(closed),"open":sum(opened),"count":n})
            output[method]={t:{**c,"lower":c["closed"]/c["count"],"upper":1-c["open"]/c["count"]}
                            for t,c in totals.items()}
        results[domain]=output
    return {"seeds":len(rows),"domains":results,"wall_seconds":sum(x["seconds"] for x in rows)}


def continuous_acrobot(rows):
    totals=defaultdict(lambda:defaultdict(Counter))
    for r in rows:
        for mass,p in r["profiles"].items():
            for h,d in p["horizons"].items():
                known=sum(a or b for a,b in zip(d["discrete_witness"],d["continuous_witness"],strict=True))
                totals[mass][h].update({"witnessed":known,"impossible":sum(d["impossible"]),"unknown":sum(d["unknown"]),
                                        "states":len(d["unknown"])})
    return {"seeds":len(rows),"masses":totals,"wall_seconds":sum(x["seconds"] for x in rows)}


def action_set_study(rows):
    results={}
    for split in ("methods","frontier"):
        if not rows[0].get(split):
            continue
        counts=defaultdict(Counter)
        loss_at_step=defaultdict(Counter)
        for record in rows:
            for name,r in record[split].items():
                c=counts[name]
                n=len(r["success"])
                c["trials"]+=n
                c["survival"]+=sum(r["success"])
                c["failure_penalized_energy_total"]+=r["energy_with_failure_penalty"]*n
                c["first_step_bad_argmax"]+=r.get("first_step_bad_argmax",0)
                c["first_step_informative"]+=r.get("first_step_informative",0)
                loss_at_step[name].update(t for t in r["first_irreversible"] if t>0)
        results[split]={name:{**c,"energy_with_failure_penalty":c["failure_penalized_energy_total"]/c["trials"],
                              "first_loss_by_step":dict(sorted(loss_at_step[name].items()))}
                        for name,c in counts.items()}
    return {"seeds":len(rows),"results":results,"mixed_action_memory":[r["mixed_multi_action_memory"] for r in rows]}


def external_witnesses(rows):
    observed=Counter()
    stamps=rows[0]["checkpoints"]
    counts=[0]*len(stamps)
    reference=[0]*len(stamps)
    for run in rows:
        observed["episodes"]+=len(run["episodes"])
        observed["initially_witnessed"]+=sum(run["initially_witnessed"])
        observed["recorded_nominal_witness"]+=sum(x[0] for x in run["actual_initial_witness"])
        observed["recorded_shift_witness"]+=sum(x[1] for x in run["actual_initial_witness"])
        for key in ("frozen_nominal","updated_nominal","frozen_shift","updated_shift"):
            observed[key]+=sum(run[key])
        for j,(known,tested) in enumerate(zip(zip(*run["verified_still_open"],strict=True),
                                                 zip(*run["reference_success"],strict=True),strict=True)):
            counts[j]+=sum(known)
            reference[j]+=sum(tested)
    return {"seeds":len(rows),"totals":observed,"positive_witness_after_each_checkpoint":dict(zip(stamps,counts,strict=True)),
            "direct_reference_success":dict(zip(stamps,reference,strict=True)),
            "wall_seconds":sum(r["seconds"] for r in rows)}


def continuous_drift(rows):
    output={}
    for case in rows[0]["cases"]:
        data=[{**r,"methods":r["cases"][case]["methods"]} for r in rows]
        case_result=visual(data,("shifted",))["domains"]["shifted"]
        for name,result in case_result.items():
            result["fit_seconds"]=sum(r["methods"][name]["fitting_seconds"] for r in data)
        output[case]={"methods":case_result,"scripted_witness":sum(sum(r["cases"][case]["scripted_witness"]) for r in rows)}
    return {"seeds":len(rows),"cases":output,"wall_seconds":sum(r["seconds"] for r in rows)}


def delay_supervision(rows, deadline):
    observed = defaultdict(lambda:defaultdict(Counter))
    by_seed = []
    for row in rows:
        log = {}
        domains = row["trials"] if "trials" in row else {k:row[k] for k in ("natural","frontier")}
        for split, methods in domains.items():
            log[split] = {}
            for method, trial in methods.items():
                n = len(trial["success"])
                timings = [t for t in trial["first_irreversible"] if t>0]
                counts = {"trials":n,"success":sum(trial["success"]),"eligible":sum(trial["initially_feasible"]),
                          "loss_before_deadline":sum(t<deadline for t in timings),
                          "sum_delay_risk":sum((deadline+1-t)/deadline for t in timings)}
                if "energy_with_failure_penalty" in trial:
                    counts["weighted_energy"] = trial["energy_with_failure_penalty"]*n
                assert len(timings)+counts["success"]==counts["eligible"]
                observed[split][method].update(counts)
                log[split][method] = counts
        by_seed.append(log)
    return {"seeds":len(rows),"deadline":deadline,"total_by_split":observed,"per_seed":by_seed,
            "fork_coverage":[r["coverage"] for r in rows],"wall_seconds":sum(x["seconds"] for x in rows)}


def visual_delay_supervision(rows):
    result = visual(rows,("old","new"))
    result["per_seed_fork_coverage"] = [r["coverage"] for r in rows]
    return result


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
        "S27-tworoom-paired-memory":lambda rows:visual(rows,("old","new")),
        "S28-tworoom-continual-suite":sweep,
        "S29-acrobot-actor-recovery":actor,
        "S30-tworoom-diagnostic":lambda rows:visual(rows,("shifted",)),
        "S31-acrobot-frontier":lambda rows:{**actor(rows),
                                          "frontier":actor([{**x,"methods":x["frontier_methods"]} for x in rows])},
        "S32-softer_heavier":memory_actor,
        "S32-reverse_heavier":memory_actor,
        "S34-tworoom-readout-update":lambda rows:visual(rows,("old","new")),
        "S35-cartpole-policy-gradient":policy_actor,
        "S36-acrobot-risk":lambda rows:{**actor(rows),
                                      "frontier":actor([{**x,"methods":x["frontier_methods"]} for x in rows])},
        "S37-tworoom-oracle":lambda rows:visual(rows,("shifted",)),
        "S38-tworoom-component-swap":lambda rows:visual(rows,("old","new")),
        "S39-cartpole-pg-confirm":policy_actor,
        "S40-tworoom-official":lambda rows:visual(rows,("old","new")),
        "S41-tworoom-visual-actor-memory":lambda rows:visual(rows,("old","new","unseen")),
        "S42-acrobot-continuous-bound":continuous_acrobot,
        "S43-tworoom-continual-confirm":sweep,
        "S44-tworoom-update-aware-actor":lambda rows:visual(rows,("old","new","unseen")),
        "S45-cartpole-set-distillation":action_set_study,
        "S46-tworoom-timing-intervals":interval_audit,
        "S47b-cartpole-set-frontier":action_set_study,
        "S48-pusht-witnesses":external_witnesses,
        "S48-reacher-witnesses":external_witnesses,
        "S49-tworoom-continuous-drift":continuous_drift,
        "S50-cartpole-set-margin":action_set_study,
        "S52-cartpole-recovery-delay":lambda rows:delay_supervision(rows,5),
        "S54-cartpole-recovery-distill":lambda rows:delay_supervision(rows,5),
        "S54b-acrobot-recovery-distill":lambda rows:delay_supervision(rows,6),
        "S56-cartpole-rollin":lambda rows:delay_supervision(rows,5),
        "S56-acrobot-rollin":lambda rows:delay_supervision(rows,6),
        "S57-tworoom-recovery-delay":visual_delay_supervision,
        "S59-tworoom-moderate":visual_delay_supervision,
        "S60-tworoom-feedback-replay":visual_delay_supervision,
        "S61-cartpole-timing-allocation":lambda rows:delay_supervision(rows,5),
        "S61-acrobot-timing-allocation":lambda rows:delay_supervision(rows,6),
        "S62-tworoom-reachability-replay":visual_delay_supervision,
        "S64-tworoom-guarded-replay":visual_delay_supervision,
    }
    for name, summarize in jobs.items():
        data = records(name)
        if data:
            report[name] = summarize(data)
    exact_pairs={"S21-cartpole-actor-recovery":(("ft","ewc"),),
                 "S29-acrobot-actor-recovery":(("ft","mir"),("mir","mir_frontier_sampling")),
                 "S31-acrobot-frontier":(("ft","mir"),("mir","mir_frontier_recovery")),
                 "S39-cartpole-pg-confirm":(("uniform_distill","critical_distill"),)}
    for name,pairs in exact_pairs.items():
        data=records(name)
        if data:
            report[name]["identical_outcome_timing"]=timing_on_shared_failures(data,pairs)
    result = ROOT/"analysis"/"recovery_suite.json"
    result.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
