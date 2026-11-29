"""Check split integrity and freeze the complete Benchmark v1 file hashes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SPLITS = ("train","validation","test")
TASKS = {"cartpole":(256,128,256),"acrobot":(256,128,256),"tworoom":(96,48,128),
         "pusht":(96,48,128),"reacher":(96,48,128)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_task(root,task,counts):
    episodes_seen,states_seen = set(),set()
    splits = {}
    norms,variants = None,None
    for role,n in zip(SPLITS,counts,strict=True):
        file = root/task/f"{role}.npz"
        with np.load(file,allow_pickle=False) as record:
            data = dict(record)
        episodes = set(map(int,data["episode"]))
        starts = data["start"]
        goal = data.get("goal",np.empty((len(starts),0)))
        coordinates = {tuple(row) for row in np.column_stack((starts,goal))}
        if len(episodes)!=n or len(coordinates)!=n or episodes_seen&episodes or states_seen&coordinates:
            raise ValueError(f"Split count or overlap error in {task}/{role}")
        if not np.isfinite(starts).all() or not np.isfinite(goal).all():
            raise ValueError(f"Invalid physical state in {task}/{role}")
        episodes_seen.update(episodes)
        states_seen.update(coordinates)
        names = data["profiles"].tolist()
        deadlines = data["deadlines"].tolist()
        settings = json.loads(data["configurations"].item())
        variant_signature = (names,deadlines,settings)
        if variants is None:
            variants = variant_signature
        elif variants!=variant_signature:
            raise ValueError(f"Mismatched protocol across {task} splits")
        info = {"file":file.relative_to(root).as_posix(),"sha256":sha(file),"scenes":n}
        if "witness_steps" in data:
            success = data["witness_steps"]
            act = data["witness_actions"]
            if not np.isfinite(act).all() or float(abs(act).max())>1.00001:
                raise ValueError(f"Invalid continuous actions {task}/{role}")
            if not (success[:,0]>0).all() or np.any(success>max(deadlines)):
                raise ValueError(f"Nominal physical witness check failed {task}/{role}")
            verified = np.stack([((success>0)&(success<=t)).sum(0) for t in deadlines],axis=1)
            normalization = (data["norm_mean"].tolist(),data["norm_std"].tolist(),data["norm_count"].item())
            if norms is None:
                norms = normalization
            elif norms!=normalization:
                raise ValueError("Normalization leaked validation or test data")
            if np.any(data["sizes"]<=0) or np.any(data["sizes"]>data["images"].shape[1]):
                raise ValueError(f"Invalid image payload {task}/{role}")
        else:
            labels,plans = data["viable_first_action"],data["witness_actions"]
            exists = labels.any(-1)
            if not exists[:,0,-1].all() or not np.array_equal(exists,plans[...,0]>=0):
                raise ValueError(f"Inconsistent exact action witnesses {task}/{role}")
            if int(data["native_replays"])!=int(exists.sum()):
                raise ValueError(f"Missing native replay qualification for {task}/{role}")
            first = np.maximum(0,plans[...,0])[...,None]
            if (exists&~np.take_along_axis(labels,first,axis=-1).squeeze(-1)).any():
                raise ValueError("An exact stored witness starts with an infeasible action")
            verified = exists.sum(0)
            info["native_replays"] = int(data["native_replays"])
        info["witness_counts_by_profile_and_deadline"] = dict(zip(names,verified.tolist(),strict=True))
        if "lance_version" in data:
            info["source_uri"] = data["source_uri"].item()
            info["lance_version"] = data["lance_version"].item()
            info["candidate_sha256"] = data["candidate_sha256"].item()
            used = int(data["previously_used_project"].sum())
            if used and role!="train":
                raise ValueError("Held split reused a development source episode")
            info["previously_used_project"] = used
        if "layout" in data:
            names_,n_ = np.unique(data["layout"],return_counts=True)
            info["layout_counts"] = dict(zip(names_.tolist(),n_.tolist(),strict=True))
        splits[role] = info
    return {"profiles":variants[0],"deadlines":variants[1],"settings":variants[2],"splits":splits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    table = {task:inspect_task(args.root,task,counts) for task,counts in TASKS.items()}
    native = args.root/"NATIVE-SHA256.txt"
    manifest = {"schema":"recovery-benchmark-v1","native_code_sha256":sha(native),"tasks":table,
                "total_scenes":sum(sum(counts) for counts in TASKS.values()),
                "total_test_scenes":sum(counts[-1] for counts in TASKS.values())}
    output = args.root/"MANIFEST.json"
    payload = (json.dumps(manifest,indent=2,allow_nan=False)+"\n").encode("utf-8")
    if output.exists() and output.read_bytes()!=payload:
        raise RuntimeError("Frozen benchmark files changed")
    if not output.exists():
        output.write_bytes(payload)
    print(manifest["total_scenes"],"scenes",manifest["total_test_scenes"],"test",sha(output))
    for name,task in table.items():
        print(name,len(task["profiles"]),task["splits"]["test"]["witness_counts_by_profile_and_deadline"])


if __name__=="__main__":
    main()
