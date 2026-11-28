"""Extract reproducible cross-room control witnesses from the published HDF5."""

import argparse
from pathlib import Path

import h5py
import hdf5plugin  # Registers the Blosc filter used by the published RGB pixels.
import numpy as np


SEEDS=(2203,2207,2213,2221)
STEPS=25
WALL=112.


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,nargs="+",default=SEEDS)
    parser.add_argument("--scenes",type=int,default=16)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    taken=set()
    with h5py.File(args.archive,"r") as f:
        state=f["pos_agent"][:]
        commands=f["action"][:]
        means=np.nanmean(commands,axis=0)
        scales=np.nanstd(commands,axis=0)
        lengths,offsets=f["ep_len"][:],f["ep_offset"][:]
        if len(lengths)!=10000 or not np.all(f["observation"][:][offsets,4:6]==[112,49]):
            raise ValueError("Unexpected episode geometry in the published TwoRoom data")
        for seed in args.seed:
            rng=np.random.default_rng(seed+30591)
            rows=[]
            for episode in rng.permutation(len(lengths)):
                ep_id=int(episode)
                if ep_id in taken or lengths[episode]<=STEPS:
                    continue
                moves=np.arange(offsets[episode],offsets[episode]+lengths[episode]-STEPS,5)
                start,target=state[moves],state[moves+STEPS]
                gap=np.linalg.norm(start-target,axis=-1)
                crossing=(start[:,0]-WALL)*(target[:,0]-WALL)<0
                opposite=np.abs(target[:,0]-WALL)>16
                potential=moves[crossing & opposite & (gap>=38) & (gap<=78)]
                if not len(potential):
                    continue
                offset=int(rng.choice(potential))
                path=commands[offset:offset+STEPS]
                if not np.isfinite(path).all():
                    continue
                saved=state[offset:offset+STEPS+1]
                rows.append((ep_id,offset-int(offsets[episode]),saved,path,f["pixels"][offset+STEPS]))
                taken.add(ep_id)
                if len(rows)==args.scenes:
                    break
            if len(rows)!=args.scenes:
                raise RuntimeError("Insufficient witnessed cross-room windows")
            episodes,steps,trajectory,actions,images=zip(*rows,strict=True)
            trajectories=np.stack(trajectory)
            path=args.output/f"{seed}.npz"
            with path.open("xb") as handle:
                np.savez_compressed(handle,episode=episodes,step=steps,start=trajectories[:,0],goal=trajectories[:,-1],
                                    states=trajectories,commands=np.stack(actions),frames=np.stack(images),
                                    norm_mean=means,norm_std=scales)
            print(seed,len(rows),path.stat().st_size,flush=True)


if __name__=="__main__":
    main()
