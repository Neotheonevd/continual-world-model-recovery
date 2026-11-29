"""Select versioned official visual windows for a fixed benchmark candidate pool."""

import argparse
import hashlib
from pathlib import Path

import lance
import numpy as np


ROLE_COUNTS = {"train":96,"validation":48,"test":128}
URIS = {"pusht":"hf://datasets/galilai-group/lewm-pusht/pusht_expert_train.lance",
        "reacher":"hf://datasets/fracapuano/lewm-reacher/train.lance"}
VERSIONS = {"pusht":1,"reacher":42}


def numeric(table,key,width):
    return table[key].combine_chunks().values.to_numpy().reshape(len(table),width)


def exclusions(cache):
    taken = set()
    for folder in cache.iterdir():
        if not (folder.name.endswith(("_eval","_train")) or folder.name=="lance_windows"):
            continue
        for path in folder.glob("*.npz"):
            with np.load(path,allow_pickle=False) as contents:
                for name in contents.files:
                    if name=="episode" or name.endswith("_episode"):
                        taken.update(map(int,contents[name]))
    return taken


def encode_pixels(row):
    if isinstance(row,dict):
        row = row["bytes"]
    return np.frombuffer(row,dtype=np.uint8)


def take_strata(anchors,strata,n,rng):
    bins = [rng.permutation(anchors[strata[anchors]==i]) for i in range(3)]
    chosen = []
    unused = []
    for j,group in enumerate(bins):
        take = min(len(group),n//3+int(j<n%3))
        chosen.extend(group[:take].tolist())
        unused.extend(group[take:].tolist())
    if len(chosen)+len(unused)<n:
        raise RuntimeError(f"Only {len(anchors)} independent episodes for {n} candidates")
    chosen.extend(rng.permutation(unused)[:n-len(chosen)].tolist())
    return np.array(chosen,dtype=int)


def export(task,cache,output,candidate_factor):
    dataset = lance.dataset(URIS[task],version=VERSIONS[task])
    coordinate_keys = ["state"] if task=="pusht" else ["qpos","qvel"]
    table = dataset.to_table(columns=["episode_idx","step_idx","action",*coordinate_keys])
    episode = table["episode_idx"].to_numpy()
    step = table["step_idx"].to_numpy()
    action = numeric(table,"action",2)
    state = numeric(table,"state",7) if task=="pusht" else np.column_stack((numeric(table,"qpos",2),numeric(table,"qvel",2)))
    order = np.lexsort((step,episode))
    a,b = order[:-25],order[25:]
    origin,goal = state[a],state[b]
    valid = (episode[a]==episode[b])&(step[b]-step[a]==25)&np.isfinite(origin).all(-1)&np.isfinite(goal).all(-1)
    if task=="pusht":
        displacement = np.linalg.norm(origin[:,2:4]-goal[:,2:4],axis=-1)
        angle = abs((origin[:,4]-goal[:,4]+np.pi)%(2*np.pi)-np.pi)
        valid &= (displacement>=18) | (angle>=np.pi/7)
        strata = np.digitize(displacement,[25,65])
    else:
        displacement = np.linalg.norm((origin[:,:2]-goal[:,:2]+np.pi)%(2*np.pi)-np.pi,axis=-1)
        valid &= displacement>=.35
        strata = np.digitize(displacement,[.65,1.4])
    forbidden = exclusions(cache)
    raw_legal = np.isfinite(action[order]).all(-1)&(abs(action[order]).max(-1)<=1.)
    invalid = np.r_[0,np.cumsum(~raw_legal)]
    valid &= invalid[25:-1]-invalid[:-26]==0
    rows = np.flatnonzero(valid)
    by_case = {}
    for row in rows:
        by_case.setdefault(int(episode[a[row]]),[]).append(int(row))
    rng = np.random.default_rng(114901 if task=="pusht" else 114907)
    anchors = np.array([rng.choice(by_case[e]) for e in sorted(by_case)])
    snapshot = str(dataset.version)
    held = anchors[~np.isin(episode[a[anchors]],list(forbidden))]
    n_val = ROLE_COUNTS["validation"]*candidate_factor if task=="pusht" else 64
    n_test = ROLE_COUNTS["test"]*candidate_factor if task=="pusht" else 172
    test = take_strata(held,strata,n_test,rng)
    validation = take_strata(held[~np.isin(held,test)],strata,n_val,rng)
    eligible = anchors[~np.isin(anchors,np.r_[test,validation])]
    training = take_strata(eligible,strata,ROLE_COUNTS["train"]*candidate_factor,rng)
    seed_roles = dict(train=training,validation=validation,test=test)
    output.mkdir(parents=True,exist_ok=True)
    for role,ids in seed_roles.items():
        pixels = dataset.take(b[ids].tolist(),columns=["pixels"])["pixels"].to_pylist()
        frames = [encode_pixels(p) for p in pixels]
        jpeg = np.zeros((len(frames),max(map(len,frames))),dtype=np.uint8)
        for i,frame in enumerate(frames):
            jpeg[i,:len(frame)] = frame
        actions = action[order[ids[:,None]+np.arange(25)]]
        path = output/f"{role}.npz"
        np.savez_compressed(path,episode=episode[a[ids]],step=step[a[ids]],start=state[a[ids]],goal=state[b[ids]],
                            commands=actions,images=jpeg,sizes=np.array(list(map(len,frames))),stratum=strata[ids],
                            source_row=b[ids],lance_version=snapshot,source_uri=URIS[task],excluded_episodes=len(forbidden),
                            previously_used_project=np.isin(episode[a[ids]],list(forbidden)))
        print(task,role,len(ids),hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=URIS,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--candidate-factor",type=int,default=2)
    args = parser.parse_args()
    export(args.task,args.cache,args.output,args.candidate_factor)


if __name__=="__main__":
    main()
