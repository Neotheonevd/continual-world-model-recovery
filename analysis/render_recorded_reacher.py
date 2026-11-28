"""Render the recorded joint angles in a neutral three-dimensional view."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

import pusht_data_bridge as bridge
import standard_visual as sv
from visual_recovery_pipeline import REACHER_DRIFT


# The joints and 120 mm link offsets follow the released Reacher XML.
# Materials, housings, lighting, and perspective affect this illustration only.
DISPLAY_MODEL = """
<mujoco model="reacher display">
  <visual>
    <global fovy="37" offwidth="900" offheight="900"/>
    <quality shadowsize="2048" offsamples="8"/>
    <headlight ambient=".30 .30 .30" diffuse=".33 .34 .36" specular=".07 .07 .07"/>
  </visual>
  <asset>
    <material name="table" rgba=".87 .86 .83 1" specular=".08"/>
    <material name="metal" rgba=".60 .66 .68 1" specular=".54" shininess=".58"/>
    <material name="housing" rgba=".19 .24 .28 1" specular=".40" shininess=".52"/>
    <material name="accent" rgba=".29 .52 .55 1" specular=".38" shininess=".42"/>
  </asset>
  <worldbody>
    <light name="studio" directional="true" pos="-.35 -.42 1.05" dir=".25 .28 -.92"
           diffuse=".68 .66 .60" ambient=".21 .20 .18" castshadow="true"/>
    <geom type="plane" size="1 1 .1" material="table"/>
    <geom type="cylinder" size=".029 .009" pos="0 0 .009" material="housing"/>
    <geom type="cylinder" size=".020 .010" pos="0 0 .026" material="metal"/>
    <body pos="0 0 .040">
      <joint type="hinge" axis="0 0 1"/>
      <geom type="capsule" fromto=".002 0 0 .119 0 0" size=".014" material="housing"/>
      <geom type="box" pos=".059 0 .003" size=".050 .010 .015" material="metal"/>
      <geom type="capsule" fromto=".021 0 .017 .098 0 .017" size=".004" material="accent"/>
      <geom type="cylinder" size=".017 .005" pos="0 0 .019" material="accent"/>
      <body pos=".12 0 0">
        <joint type="hinge" axis="0 0 1"/>
        <geom type="cylinder" size=".016 .016" material="housing"/>
        <geom type="cylinder" size=".0135 .004" pos="0 0 .019" material="metal"/>
        <geom type="capsule" fromto=".012 0 0 .113 0 0" size=".011" material="housing"/>
        <geom type="box" pos=".064 0 .001" size=".044 .008 .012" material="metal"/>
        <geom type="cylinder" size=".008 .009" pos=".12 0 .001" material="accent"/>
        <geom type="cylinder" size=".006 .012" pos=".12 0 -.016" material="housing"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def scene_poses(archive, bundle):
    path = bundle / "reacher" / "pipeline_eval" / f"{archive['seed']}.npz"
    with np.load(path, allow_pickle=False) as stored:
        windows = dict(stored)
    row = int(np.flatnonzero(windows["episode"] == archive["qualifying_episode"])[0])
    env = sv.make_env("reacher")
    try:
        bridge.initialize(env, windows, row, "reacher", training=True)
        start = sv.observation(env, "reacher")
        gain = np.asarray(REACHER_DRIFT[-1], dtype=np.float32)
        for command in windows["commands"][row]:
            env.step(bridge.apply_gain(command, gain))
        goal = sv.observation(env, "reacher")
    finally:
        env.close()
    selected, original = (archive["traces"][name]["positions"] for name in ("selected", "original"))
    return {
        "initial": start.tolist(), "after_probe": selected[4], "moving": selected[12],
        "selected_50": selected[-1], "original_30": original[29], "original_50": original[-1],
        "goal": goal.tolist(),
    }


def render(poses, output):
    model = mujoco.MjModel.from_xml_string(DISPLAY_MODEL)
    state = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (.096, .055, .025)
    camera.distance = .42
    camera.azimuth = 118
    camera.elevation = -58
    with mujoco.Renderer(model, width=654, height=560, max_geom=300) as viewer:
        for name, pose in poses.items():
            state.qpos[:] = pose
            mujoco.mj_forward(model, state)
            viewer.update_scene(state, camera=camera)
            Image.fromarray(viewer.render()).save(output / f"{name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("bench/lewm"))
    parser.add_argument("--record", type=Path, default=Path("exports/reacher_method_figure/record.json"))
    parser.add_argument("--out", type=Path, default=Path("exports/reacher_pose_views"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    poses = scene_poses(json.loads(args.record.read_text(encoding="utf-8")), args.bundle)
    render(poses, args.out)
    (args.out / "poses.json").write_text(json.dumps(poses, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
