"""Prepare author-sampled holdout scenes disjoint from development episodes."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from export_benchmark_official import exclusions


TASKS = ("pusht","reacher")
PROFILES = {"nominal":(0.,1.,0),"rotation_35":(35.,1.,0),"gain_075":(0.,.75,0),"delay_2":(0.,1.,2)}


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def encode(frames):
    payload = []
    for image in frames:
        buffer = BytesIO()
        Image.fromarray(image).save(buffer,format="PNG")
        payload.append(buffer.getvalue())
    sizes = np.array(list(map(len,payload)))
    encoded = np.zeros((len(payload),sizes.max()),dtype=np.uint8)
    for i,row in enumerate(payload):
        encoded[i,:len(row)] = np.frombuffer(row,dtype=np.uint8)
    return encoded,sizes


def extract(task,args):
    pointer = args.inputs/f"{task}-inputs.json"
    metadata = json.loads(pointer.read_bytes())
    original = args.inputs/"datasets"/(metadata["dataset_name"]+".h5")
    if file_sha(original)!=metadata["file_sha256"]:
        raise ValueError("Source materialized data hash differs from official input manifest")
    blocked = exclusions(args.bundle/task)
    split_hashes = {}
    for role in ("train","validation","test"):
        path = args.frozen/task/f"{role}.npz"
        with np.load(path,allow_pickle=False) as archive:
            blocked.update(archive["episode"].tolist())
        split_hashes[role] = file_sha(path)
    episodes = np.asarray(metadata["selected_episode"])
    keep = ~np.isin(episodes,list(blocked))
    rows = np.asarray(metadata["selected_raw_rows"])[keep]
    offset = metadata["goal_offset"]
    with h5py.File(original,"r") as file:
        pixels,sizes = encode(file["pixels"][rows+offset])
        if task=="pusht":
            start,goal = file["state"][rows],file["state"][rows+offset]
            distance = np.linalg.norm(start[:,2:4]-goal[:,2:4],axis=-1)
            stratum = np.digitize(distance,[25,65])
        else:
            start = np.column_stack((file["qpos"][rows],file["qvel"][rows]))
            goal = file["qpos"][rows+offset]
            distance = np.linalg.norm((start[:,:2]-goal+np.pi)%(2*np.pi)-np.pi,axis=-1)
            stratum = np.digitize(distance,[.65,1.4])
        commands = np.stack([file["action"][row:row+offset] for row in rows])
    if len(np.unique(episodes[keep]))!=len(rows):
        raise ValueError("Expected one independently paired row per author episode")
    return {"episode":episodes[keep],"start":start,"goal":goal,"commands":commands,"images":pixels,
            "sizes":sizes,"stratum":stratum,"source_raw_row":rows,"step":np.asarray(metadata["selected_steps"])[keep]}, {
                "task":task,"source_manifest_sha256":file_sha(pointer),"source_format":metadata["format"],
                "frozen_split_hashes":split_hashes,"rows_original":len(episodes),"rows_held":len(rows),
                "excluded_episode":episodes[~keep].tolist(),"kept_episode":episodes[keep].tolist()}


def qualify(task, data):
    from build_benchmark_v1 import source_witness
    import standard_visual as sv

    environment = sv.make_env(task)
    try:
        hit = [[source_witness(environment,task,data,i,profile,settings)[0] for profile,settings in PROFILES.items()]
               for i in range(len(data["episode"]))]
    finally:
        environment.close()
    return {**data,"profiles":np.array(list(PROFILES)),"witness_steps":np.asarray(hit),"deadlines":np.array([25,35,50])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path)
    p.add_argument("--bundle",type=Path,default=Path("bench/lewm"))
    p.add_argument("--frozen",type=Path,default=Path("bench/v1"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--qualify",action="store_true")
    args = p.parse_args()
    if args.inputs is None and not args.qualify:
        p.error("Provide official source input views or qualify previously extracted scenes")
    args.output.mkdir(parents=True,exist_ok=True)
    for task in TASKS:
        data_path = args.output/f"{task}.npz"
        json_path = args.output/f"{task}.json"
        if args.inputs is not None:
            data,report = extract(task,args)
        else:
            report = json.loads(json_path.read_bytes())
            if file_sha(data_path)!=report["dataset_sha256"]:
                raise ValueError("Holdout archive changed since extraction")
            with np.load(data_path,allow_pickle=False) as saved:
                data = dict(saved)
        if args.qualify:
            data = qualify(task,data)
            report["positive_witnesses"] = dict(zip(PROFILES,(data["witness_steps"]>0).sum(0).tolist(),strict=True))
            report["initially_complete"] = dict(zip(PROFILES,(data["witness_steps"]==0).sum(0).tolist(),strict=True))
        temporary = data_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary,**data)
        temporary.replace(data_path)
        report["dataset_sha256"] = file_sha(data_path)
        report["motion_strata"] = np.bincount(data["stratum"],minlength=3).tolist()
        json_path.write_bytes((json.dumps(report,indent=2)+"\n").encode())
        print(task,report["rows_held"],report["motion_strata"],report.get("positive_witnesses"),flush=True)


if __name__ == "__main__":
    main()
