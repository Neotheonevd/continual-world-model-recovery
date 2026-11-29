"""Invoke the published LeWorldModel evaluation with provenance and row checks."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from run import write_json


PROJECT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def plain(metrics):
    return {name:value.tolist() if hasattr(value,"tolist") else value for name,value in metrics.items()}


def evaluate(args, capture, config_record):
    os.environ["STABLEWM_HOME"] = str(args.data.resolve())
    import hydra
    from omegaconf import OmegaConf
    import stable_worldmodel as swm
    import torch

    torch.set_num_threads(2)
    script = args.upstream / "eval.py"
    sys.path.insert(0,str(args.upstream.resolve()))
    spec = importlib.util.spec_from_file_location("published_lewm_eval",script)
    published = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(published)
    inputs = json.loads((args.data / f"{args.task}-inputs.json").read_text())
    cohort = json.loads(args.cohort.read_bytes()) if args.cohort is not None else None
    calibration = None
    if args.calibration is not None:
        with np.load(args.calibration,allow_pickle=False) as train:
            center = train["norm_mean"].astype(np.float64)
            scale = train["norm_std"].astype(np.float64)
            calibration = np.stack((center-scale,center+scale))
        config_record["replacement_action_calibration"] = {"mean":center.tolist(),"scale":scale.tolist(),
                                                            "source_sha256":digest(args.calibration)}
    dataset_file = args.data / "datasets" / (inputs["dataset_name"]+".h5")
    if digest(dataset_file)!=inputs["file_sha256"]:
        raise ValueError("Prepared inputs do not match their evaluation manifest")
    required = set(inputs["materialized_pixel_rows"])
    fit_world = swm.World
    fit_dataset = published.get_dataset

    def checked_dataset(cfg, dataset_name):
        dataset = fit_dataset(cfg,dataset_name)
        get_row = dataset.get_row_data
        get_slice = dataset._load_slice
        get_column = dataset.get_col_data

        def checked_rows(rows):
            if any(int(row) not in required for row in np.atleast_1d(rows)):
                raise ValueError("Official sampler requested an unmaterialized row")
            return get_row(rows)

        def checked_slice(ep, start, end):
            offset = int(dataset.offsets[ep])
            if any(row not in required for row in range(offset+start,offset+end)):
                raise ValueError("Official evaluator requested an unmaterialized frame")
            return get_slice(ep,start,end)

        dataset.get_row_data = checked_rows
        dataset._load_slice = checked_slice
        if calibration is not None:
            # The upstream scaler's fit receives two values with the frozen mean and variance.
            dataset.get_col_data = lambda name: calibration if name=="action" else get_column(name)
        return dataset

    class CheckedWorld(fit_world):
        def __init__(self,*values,**kwargs):
            super().__init__(*values,**kwargs)
            if args.profile == "rotation_35":
                angle = np.deg2rad(35.)
                c,s = np.cos(angle),np.sin(angle)
                matrix = np.asarray([[c,s],[-s,c]],dtype=np.float32)
                for wrapped in self.envs.envs:
                    env = wrapped.unwrapped
                    original = env.step

                    def rotated(action, step=original):
                        return step(np.clip(np.asarray(action,dtype=np.float32)@matrix.T,-1,1))

                    env.step = rotated

        def evaluate(self, **kwargs):
            if kwargs["episodes_idx"]!=inputs["selected_episode"] or kwargs["start_steps"]!=inputs["selected_steps"]:
                raise ValueError("Official sampler did not match recorded scene indices")
            if not args.video:
                kwargs["video"] = None
            measure = time.perf_counter()
            output = super().evaluate(**kwargs)
            capture.update(metrics=plain(output), seconds=time.perf_counter()-measure)
            if cohort is not None:
                use = np.isin(kwargs["episodes_idx"],cohort["kept_episode"])
                if cohort["task"]!=args.task or int(use.sum())!=cohort["rows_held"]:
                    raise ValueError("The registered disjoint cohort does not match evaluation episodes")
                success = np.asarray(output["episode_successes"])[use]
                capture["heldout"] = {"episodes":np.asarray(kwargs["episodes_idx"])[use].tolist(),
                                      "successes":success.tolist(),"success":int(success.sum()),"count":len(success)}
            return output

    swm.World = CheckedWorld
    published.get_dataset = checked_dataset
    model = str(args.checkpoint.resolve()) if args.policy=="frozen" else "random"
    overrides = [f"seed={inputs['seed']}",f"eval.num_eval={inputs['count']}",
                 f"policy={model}", f"output.filename={args.name}-upstream.txt"]
    if args.reduced_cem:
        overrides.extend(("solver.num_samples=160","solver.n_steps=16","solver.topk=16"))
    with hydra.initialize_config_dir(config_dir=str((args.upstream/"config/eval").resolve()),version_base=None):
        cfg = hydra.compose(config_name=args.task,overrides=overrides)
        cfg.world.max_episode_steps = 2*cfg.eval.eval_budget
        config_record["upstream_resolved"] = OmegaConf.to_container(cfg,resolve=True)
        config_record["dataset"] = inputs
        config_record["dependencies"] = {name:version(name) for name in ("stable-worldmodel","stable-pretraining",
                                         "hydra-core","torch","numpy","h5py","gymnasium","mujoco","pymunk","dm-control")}
        config_record["upstream_eval_sha256"] = digest(script)
        if args.policy=="frozen":
            config_record["weights_sha256"] = digest(args.checkpoint)
        if cfg.eval.goal_offset_steps!=inputs["goal_offset"]:
            raise ValueError("Prepared and official goal offsets differ")
        published.run.__wrapped__(cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--task",choices=("pusht","reacher"),required=True)
    p.add_argument("--policy",choices=("frozen","random"),required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--profile",choices=("nominal","rotation_35"),default="nominal")
    p.add_argument("--cohort",type=Path)
    p.add_argument("--calibration",type=Path,help="Substitute the frozen training action calibration only")
    p.add_argument("--reduced-cem",action="store_true",help="Use the 160-by-16 search budget in the official solver")
    p.add_argument("--video",action="store_true")
    args = p.parse_args()
    if args.policy=="frozen" and args.checkpoint is None:
        p.error("A published checkpoint file is required for frozen evaluation")
    root = PROJECT/"runs"/args.name
    part = root/"42"
    part.mkdir(parents=True,exist_ok=False)
    files = [Path(__file__),PROJECT/"src/prepare_lewm_official_eval.py", args.upstream/"eval.py"]
    for source in files:
        (root/source.name).write_bytes(source.read_bytes())
    plan = "lewm_official_continual_check" if args.cohort is not None else "lewm_official_baseline"
    if args.calibration is not None or args.reduced_cem:
        plan = "lewm_official_calibration_check"
    (root/"plan.md").write_bytes((PROJECT/f"configs/{plan}.md").read_bytes())
    meta = {"sources":{source.name:digest(source) for source in files},
            "started":datetime.now(timezone.utc).isoformat(),"status":"running","command":sys.argv}
    config = {key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    capture = {}
    write_json(part/"metadata.json",meta)
    write_json(part/"config.json",config)
    try:
        evaluate(args,capture,config)
        write_json(part/"metrics.json",capture)
        meta["status"] = "ok"
    except Exception as error:
        meta.update(status="error",error=repr(error))
        raise
    finally:
        write_json(part/"config.json",config)
        meta["ended"] = datetime.now(timezone.utc).isoformat()
        write_json(part/"metadata.json",meta)


if __name__ == "__main__":
    main()
