"""Assemble and check the indexed scenarios for the recovery benchmark."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/"bench"/"lewm"
RUNS = ROOT/"runs"
TASK_SOURCES = {"pusht":"https://huggingface.co/datasets/galilai-group/lewm-pusht",
                "reacher":"https://huggingface.co/datasets/fracapuano/lewm-reacher",
                "tworoom":"https://huggingface.co/datasets/quentinll/lewm-tworooms"}
SOURCES = {"pusht":"S55-pusht-qualification", "reacher":"S55b-reacher-qualification"}


def completed(run):
    for meta in sorted((RUNS/run).glob("*/metadata.json")):
        if json.loads(meta.read_text())["status"] == "ok":
            yield int(meta.parent.name), json.loads(meta.with_name("metrics.json").read_text())


def episodes(path, training=False):
    values = set()
    for file in path.glob("*.npz"):
        with np.load(file,allow_pickle=False) as data:
            fields = (k for k in data.files if k.endswith("_episode")) if training else ("episode",)
            for key in fields:
                values.update(map(int,data[key]))
    return values


def index_arrays(path):
    with np.load(path,allow_pickle=False) as data:
        new_ids = [int(v) for v in data["episode"]]
        if len(set(new_ids)) != len(new_ids):
            raise ValueError(f"Non-unique episode IDs in {path.name}")
        for key in ("start","goal","commands"):
            values = data[key]
            if len(values) != len(new_ids) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {key} in {path.name}")
        commands = data["commands"]
        if commands.ndim!=3 or commands.shape[-1]!=2 or np.max(abs(commands))>1+1e-6:
            raise ValueError(f"Invalid actions in {path.name}")
        key = "step" if "step" in data else "start_step"
        stamps = data[key] if key in data else np.full(len(new_ids),-1)
        rows = [{"episode":episode,"start_step":int(t) if t>=0 else None,
                 "initial_state":state.tolist(),"goal_state":goal.tolist()}
                for episode,t,state,goal in zip(new_ids,stamps,data["start"],data["goal"],strict=True)]
    return new_ids,rows


def file_record(path, rows):
    return {"local_data_path":path.relative_to(ROOT).as_posix(),
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"scenarios":rows}


def external(task):
    root = BUNDLE/task
    prior_eval = set().union(*(episodes(path) for path in root.iterdir()
                               if (path.name.endswith("_eval") or path.name=="lance_windows")
                               and path.name!="qualification_eval"))
    training = set().union(*(episodes(path,training=True) for path in root.iterdir() if path.name.endswith("_train")))
    previous = dict(completed(f"S48-{task}-witnesses"))
    outcome = dict(completed(SOURCES[task]))
    seen = set()
    groups = []
    totals = Counter()
    profiles = Counter()
    independent_coordinates = set()
    for seed,result in previous.items():
        path = root/"novel_eval"/f"{seed}.npz"
        ids,rows = index_arrays(path)
        if ids != result["episodes"] or set(ids)&training:
            raise ValueError(f"Development group does not match its source {task}/{seed}")
        groups.append({**file_record(path,rows),"role":"previous_timing_audit","seed":seed,
                       "evidence_run":f"S48-{task}-witnesses"})
        independent_coordinates.update((tuple(r["initial_state"]),tuple(r["goal_state"])) for r in rows)
    for path in sorted((root/"qualification_eval").glob("*.npz")):
        seed = int(path.stem)
        ids, rows = index_arrays(path)
        if set(ids)&(prior_eval|training|seen):
            raise ValueError(f"Episode leakage in {task}/{seed}")
        pairs = {(tuple(r["initial_state"]),tuple(r["goal_state"])) for r in rows}
        if len(pairs)!=len(rows) or pairs&independent_coordinates:
            raise ValueError(f"Repeated coordinates in {task}/{seed}")
        independent_coordinates.update(pairs)
        seen.update(ids)
        result = outcome.get(seed)
        if result is not None:
            if ids!=result["episodes"] or [r["start_step"] for r in rows]!=result["start_steps"]:
                raise ValueError(f"Mismatched qualification output in {task}/{seed}")
            by_method = result["witness_steps"]
            for j,r in enumerate(rows):
                start_proof = by_method["nominal"][j]
                if start_proof is not None and start_proof>0:
                    totals["initially_witnessed"] += 1
                    totals["frozen_success"] += result["frozen_success"][j]
                    random_step = result["random_success_steps"][j]
                    totals["random_success"] += int(random_step is not None and random_step>0)
                    for name, clocks in by_method.items():
                        profiles[name] += int(clocks[j] is not None and clocks[j]>0)
                r["witness_steps"] = {name:clocks[j] for name,clocks in by_method.items()}
            totals["audited_windows"] += len(rows)
        package = ROOT/"benchmark"/"qualification"/task/path.name
        record = file_record(path,rows)
        if hashlib.sha256(package.read_bytes()).hexdigest()!=record["sha256"]:
            raise ValueError(f"Packaged qualification split mismatch for {task}/{seed}")
        groups.append({**record,"role":"qualification","seed":seed,"packaged_data_path":package.relative_to(ROOT).as_posix(),
                       "evidence_run":None if result is None else SOURCES[task]})
    return {"source":TASK_SOURCES[task],"native_deadline":50,"action_range":[-1,1],
            "new_qualification_windows":len(seen),"prior_evaluation_episodes_excluded":len(prior_eval),
            "training_episodes_excluded":len(training),"qualification_audit":dict(totals),
            "positive_witness_by_profile":dict(profiles), "groups":groups}


def tworoom():
    fields = []
    seen = set()
    coordinates = set()
    for seed,result in completed("S43-tworoom-continual-confirm"):
        data = result["scenes"]
        ids = {v["episode"] for v in data}
        pairs = {(tuple(v["start"]),tuple(v["goal"])) for v in data}
        if len(ids)!=len(data) or len(pairs)!=len(data) or ids&seen or pairs&coordinates:
            raise ValueError("TwoRoom scenario overlap")
        seen.update(ids)
        coordinates.update(pairs)
        fields.append({"role":"confirmation","seed":seed,"scenarios":data,"evidence_run":"S43-tworoom-continual-confirm"})
    official = []
    for seed,result in completed("S40-tworoom-official"):
        path = BUNDLE/"tworoom"/"official_windows"/f"{seed}.npz"
        ids,rows = index_arrays(path)
        if ids != result["episodes"]:
            raise ValueError(f"TwoRoom official group {seed} mismatches source")
        official.append({**file_record(path,rows),"role":"published_trajectory_audit","seed":seed,
                         "evidence_run":"S40-tworoom-official"})
    return {"source":TASK_SOURCES["tworoom"],"native_deadlines":[10,15,20,25,40],
            "confirmation_configurations":60,"generated_scenarios":len(seen),"generated_groups":fields,
            "published_scenarios":sum(len(x["scenarios"]) for x in official),"published_groups":official}


def pusht_evidence():
    prior = dict(completed("S48-pusht-witnesses"))
    output = {}
    for run in ("S53b-pusht-contact-certificate","S53c-pusht-contact-certificate"):
        counts = Counter()
        for seed,result in completed(run):
            old = prior[seed]
            values = result["methods"]["ft"]
            if result["episodes"]!=old["episodes"] or [int(x is not None) for x in values["success_step"]]!=old["updated_nominal"]:
                raise ValueError(f"PushT nominal recurrence does not match S48 on seed {seed}")
            for t,witnesses in zip(values["first_certificate"],old["verified_still_open"],strict=True):
                if t is not None and any(known and k>=t for k,known in zip(old["checkpoints"],witnesses,strict=True)):
                    raise ValueError(f"Positive continuation contradicts {run} seed {seed}")
            times = values["first_certificate"]
            counts.update({"trials":len(times),"advance_certificate":sum(t is not None for t in times),
                           "certificate_at_least_two_steps_early":sum(t is not None and t<=48 for t in times)})
        if counts:
            output[run] = dict(counts)
    return output


def dynamics_calibration(task, indexed):
    by_seed = {group["seed"]:[row["episode"] for row in group["scenarios"]]
               for group in indexed["groups"] if group["role"]=="qualification"}
    output = {}
    for seed,row in completed(f"S58-{task}-dynamics"):
        if row["episodes"]!=by_seed[seed]:
            raise ValueError(f"Dynamic calibration is not aligned with indexed windows for {task}/{seed}")
        output[seed] = {}
        for name,profile in row["profiles"].items():
            known = [t is not None and t>0 for t in profile["witness_steps"]]
            successes = profile["frozen_success"]
            cutoff = profile["closure_certificate"]
            if any(ok and value is not None for ok,value in zip(successes,cutoff,strict=True)):
                raise ValueError(f"Certificate contradicted by calibration success for {task}/{seed}/{name}")
            output[seed][name] = {"condition":profile["profile"],"scenarios":len(known),"known_viable":sum(known),
                                  "frozen_success":sum(successes),"frozen_success_on_viable":sum(a and b for a,b in zip(known,successes,strict=True)),
                                  "early_certificates":sum(v is not None for v in cutoff),
                                  "physical_suffix_replay_checks":profile["suffix_replay_checks"]}
    return output


def main():
    data = {"protocol":"BENCHMARK-PROTOCOL.md","version":"0.1-development",
            "state_control_anchors":{"cartpole":"S50-cartpole-set-margin","acrobot":"S29-acrobot-actor-recovery"},
            "tworoom":tworoom(),"pusht":external("pusht"),"reacher":external("reacher"),
            "pusht_recovery_audit":pusht_evidence()}
    for task in ("pusht","reacher"):
        data[task]["closed_loop_dynamics_calibration"] = dynamics_calibration(task,data[task])
    path = ROOT/"analysis"/"benchmark_manifest.json"
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for task in ("pusht","reacher"):
        print(task,data[task]["new_qualification_windows"],data[task]["qualification_audit"])
    print("TwoRoom",data["tworoom"]["generated_scenarios"],data["tworoom"]["published_scenarios"])


if __name__=="__main__":
    main()
