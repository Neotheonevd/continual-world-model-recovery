"""Materialize the inputs the released LeWorldModel evaluator will access."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from export_benchmark_official import URIS, VERSIONS, numeric


DATA_NAMES = {"pusht": "pusht_expert_train", "reacher": "dmc/reacher_random"}
STATE_COLUMNS = {"pusht": ("action", "state", "proprio"), "reacher": ("action", "qpos", "qvel")}


def sampled_rows(episode, steps, seed, count, offset):
    identities, positions, index = np.unique(episode, return_index=True, return_inverse=True)
    lengths = np.zeros(len(identities), dtype=steps.dtype)
    np.maximum.at(lengths, index, steps + 1)
    block_order = np.argsort(positions)
    offsets = positions[block_order]
    expected_offsets = np.r_[0, np.cumsum(lengths[block_order][:-1])]
    if not np.array_equal(offsets, expected_offsets) or lengths.sum() != len(episode):
        raise ValueError("Source episodes are not contiguous complete windows")
    if not np.array_equal(np.arange(len(steps)) - positions[index], steps):
        raise ValueError("Source ordinal and timestamp differ")
    if not np.array_equal(identities[block_order], np.arange(len(identities))):
        raise ValueError("Source episode IDs differ from HDF5 group IDs")
    eligible = np.flatnonzero(steps <= lengths[index] - offset - 1)
    picked = np.sort(eligible[np.random.default_rng(seed).choice(len(eligible)-1, size=count, replace=False)])
    rows = np.unique((picked[:, None] + np.arange(offset+1)).ravel())
    return picked, rows, lengths, offsets, len(eligible)


def export(task, output, seed, count, offset, native):
    if native is not None:
        with h5py.File(native, "r") as source:
            return native_view(task, output, seed, count, offset, source, str(native.name))
    import lance

    uri, version = URIS[task], VERSIONS[task]
    source = lance.dataset(uri, version=version)
    names = ["episode_idx", "step_idx", *STATE_COLUMNS[task]]
    if "seed" in source.schema.names:
        names.append("seed")
    table = source.to_table(columns=names)
    columns = {}
    for name in names:
        width = getattr(table[name].type, "list_size", None)
        columns[name] = numeric(table, name, width) if width else table[name].to_numpy()

    def frames(rows):
        images = source.take(rows.tolist(), columns=["pixels"])["pixels"].to_pylist()
        return [np.asarray(Image.open(BytesIO(jpeg)).convert("RGB")) for jpeg in images]

    return write_view(task, output, seed, count, offset, columns, frames,
                      {"format":"lance_jpeg", "source":uri, "version":int(version)})


def native_view(task, output, seed, count, offset, source, name):
    """Use exact original RGB without unpacking unrelated image rows."""
    names = set(source) & {"episode_idx", "ep_idx", "step_idx", "seed", *STATE_COLUMNS[task]}
    columns = {key:source[key][:] for key in sorted(names)}
    if "episode_idx" not in columns:
        columns["episode_idx"] = columns.pop("ep_idx").reshape(-1)
    for key in ("step_idx", "episode_idx", "seed"):
        if key in columns:
            columns[key] = columns[key].reshape(-1)

    def frames(rows):
        values = source["pixels"][rows]
        return values.transpose(0,2,3,1) if values.shape[1]==3 else values

    return write_view(task, output, seed, count, offset, columns, frames,
                      {"format":"native_hdf5", "source":name})


def write_view(task, output, seed, count, offset, columns, frames, provenance):
    episode, steps = (columns[name].astype(np.int64) for name in ("episode_idx", "step_idx"))
    picked, rows, lengths, offsets, eligible = sampled_rows(episode, steps, seed, count, offset)
    destination = output / "datasets" / (DATA_NAMES[task]+".h5")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".h5.part")
    with h5py.File(temporary, "w") as stored:
        for name, values in columns.items():
            stored.create_dataset(name, data=values, compression="lzf", shuffle=True)
        stored.create_dataset("ep_len", data=lengths)
        stored.create_dataset("ep_offset", data=offsets)
        pixels = stored.create_dataset("pixels", shape=(len(steps),224,224,3), dtype="u1",
                                       chunks=(1,224,224,3), compression="lzf", fillvalue=0)
        for chunk in np.array_split(rows, (len(rows)+95)//96):
            values = np.asarray(frames(chunk))
            if values.dtype != np.uint8 or values.shape != (len(chunk),224,224,3):
                raise ValueError(f"Unexpected image shape or dtype {values.shape} {values.dtype}")
            pixels[chunk] = values
        stored.attrs["evaluation_seed"] = seed
        stored.attrs["frames_materialized"] = len(rows)
    temporary.replace(destination)
    with destination.open("rb") as handle:
        file_sha256 = hashlib.file_digest(handle,"sha256").hexdigest()
    report = {**provenance,"task":task,"dataset_name":DATA_NAMES[task],"seed":seed,"count":count,
              "goal_offset":offset,"episodes_total":len(lengths),"rows_total":len(steps),"eligible":eligible,
              "selected_raw_rows":picked.tolist(),"selected_episode":episode[picked].tolist(),
              "selected_steps":steps[picked].tolist(),"materialized_pixel_rows":rows.tolist(),
              "file_sha256":file_sha256}
    (output/f"{task}-inputs.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(task,provenance["format"],eligible,len(rows),destination.stat().st_size,flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=DATA_NAMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--offset", type=int, default=25)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    export(args.task,args.output,args.seed,args.count,args.offset,args.native)


if __name__ == "__main__":
    main()
