"""Render frozen benchmark poses in a unified, illustrative MuJoCo view."""

from pathlib import Path

import mujoco
import numpy as np
from matplotlib.colors import to_rgb


TEAL = "#315b60"
AMBER = "#b77c43"
METAL = "#6a6c67"


def values(seq):
    return " ".join(f"{float(x):.6f}" for x in seq)


class Scene:
    def __init__(self, offset=0):
        self.geoms = []
        self.offset = offset
        self.box((.60,.42,-.057), (.59,.40,.046), "#c7ab87")
        self.box((.60,.42,-.006), (.59,.40,.012), "#f5e6ce")

    def place(self, point):
        x, y, z = point
        return x+self.offset, y, z

    def add(self, kind, color, size, placement):
        self.geoms.append(
            f'<geom type="{kind}" size="{values(size)}" rgba="{values((*to_rgb(color),1))}" '
            f'{placement} material="display"/>'
        )

    def box(self, pos, half, color, yaw=0):
        self.add("box", color, half, f'pos="{values(self.place(pos))}" euler="0 0 {yaw:.6f}"')

    def disk(self, pos, radius, half, color):
        self.add("cylinder", color, (radius,half), f'pos="{values(self.place(pos))}"')

    def sphere(self, pos, radius, color):
        self.add("sphere", color, (radius,), f'pos="{values(self.place(pos))}"')

    def rod(self, a, b, radius, color):
        self.add("capsule", color, (radius,), f'fromto="{values((*self.place(a),*self.place(b)))}"')

    def render(self, focus, distance, azimuth, elevation):
        xml = f"""
<mujoco>
  <compiler angle="radian"/>
  <statistic center="3.3 .42 .32" extent="6"/>
  <visual>
    <global fovy="34" offwidth="1600" offheight="500"/>
    <quality shadowsize="2048" offsamples="8"/>
    <headlight ambient=".18 .18 .18" diffuse=".20 .20 .20" specular=".10 .10 .10"/>
    <map znear=".02"/>
  </visual>
  <asset>
    <material name="display" specular=".24" shininess=".42"/>
    <texture type="skybox" builtin="gradient" rgb1=".93 .88 .79" rgb2=".93 .88 .79"
             width="128" height="256"/>
  </asset>
  <worldbody>
    <light pos="-.6 -.8 2.3" dir=".46 .44 -.9" directional="true" castshadow="true"
           ambient=".17 .15 .12" diffuse=".54 .52 .48" specular=".22 .19 .16"/>
    <light pos="1.9 1.4 1.6" dir="-.62 -.3 -.65" directional="true" castshadow="false"
           ambient=".13 .14 .15" diffuse=".17 .19 .23"/>
    <geom type="plane" pos="0 0 -.112" size="100 100 1" rgba=".91 .86 .78 1"/>
    {''.join(self.geoms)}
  </worldbody>
</mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = focus
        camera.distance = distance
        camera.azimuth = azimuth
        camera.elevation = elevation
        with mujoco.Renderer(model,width=1600,height=500,max_geom=160) as renderer:
            renderer.update_scene(data,camera=camera)
            return renderer.render().copy()


def cartpole(scene, row):
    x, theta = row["start"][:2]
    pivot = np.array((.62+.19*x,.44,.235))
    tip = pivot + .68*np.array((np.sin(theta),0,np.cos(theta)))
    for y in (.30,.57):
        scene.box((.61,y,.051),(.48,.030,.028),METAL)
    for dx in (-.13,.13):
        for y in (.30,.57):
            scene.sphere((pivot[0]+dx,y,.104),.061,"#363633")
    scene.box((pivot[0],.438,.163),(.182,.139,.07),TEAL)
    scene.rod(pivot,tip,.043,AMBER)
    scene.sphere(pivot,.057,"#e4c291")


def acrobot(scene, row):
    theta, elbow = row["start"][:2]
    pivot = np.array((.68,.44,.86))
    hinge = pivot+.31*np.array((np.sin(theta),0,-np.cos(theta)))
    tip = hinge+.31*np.array((np.sin(theta+elbow),0,-np.cos(theta+elbow)))
    scene.box((.80,.62,.426),(.034,.045,.422),METAL)
    scene.rod((.80,.62,.84),pivot,.031,METAL)
    scene.rod(pivot,hinge,.045,TEAL)
    scene.rod(hinge,tip,.040,AMBER)
    for point in (pivot,hinge,tip):
        scene.sphere(point,.047,"#dcc5a0")


def tworoom(scene, row):
    if row["layout"] != "base":
        raise ValueError("The overview uses the base-layout TwoRoom trial.")
    start, goal = (np.asarray(row[k])/224*[1.10,.76]+[.05,.04] for k in ("start","goal"))
    scene.disk((*goal,.013),.065,.009,"#a6a38b")
    opening = .76*14/224
    center = .04+.76*49/224
    for y0,y1 in ((.03,center-opening),(center+opening,.81)):
        scene.box((.60,(y0+y1)/2,.135),(.029,(y1-y0)/2,.135),"#a89479")
    scene.sphere((*start,.063),.055,TEAL)


def pusht(scene, row):
    def block(pose,z,half,color):
        center = np.asarray(pose[2:4])/512*[1.10,.76]+[.05,.04]
        angle = -float(pose[4])
        for offset,shape in ((.078,(.154,.037)),(-.064,(.043,.106))):
            xy = center + offset*np.array((-np.sin(angle),np.cos(angle)))
            scene.box((*xy,z),(*shape,half),color,angle)

    block(row["goal"],.011,.007,"#a6a38b")
    block(row["start"],.048,.037,AMBER)
    pusher = np.asarray(row["start"][:2])/512*[1.10,.76]+[.05,.04]
    scene.disk((*pusher,.049),.052,.041,TEAL)


def reacher(scene, row):
    def chain(angles):
        angle = np.cumsum(angles)
        vectors = .31*np.c_[np.cos(angle),np.sin(angle),np.zeros(2)]
        return np.vstack((base,base+np.cumsum(vectors,axis=0)))

    base = np.array((.62,.41,.157))
    a,b,c = chain(row["start"][:2])
    goal = chain(row["goal"])[-1]
    scene.disk((*goal[:2],.014),.059,.010,"#a6a38b")
    scene.disk((*base[:2],.064),.107,.055,METAL)
    scene.disk((*base[:2],.125),.080,.026,"#998e79")
    scene.rod(a,b,.057,TEAL)
    scene.rod(b,c,.044,"#a0957c")
    for point in (a,b,c):
        scene.sphere(point,.055,"#d8bf97")


BUILDERS = dict(cartpole=cartpole, acrobot=acrobot, tworoom=tworoom, pusht=pusht, reacher=reacher)


def render_benchmark(tasks):
    """Compose five scene illustrations in one shared view."""
    root = Path(__file__).resolve().parents[1]
    montage = Scene()
    montage.geoms.clear()
    spacing = 1.33
    for index, task in enumerate(tasks):
        with np.load(root/"benchmark/v1"/task/"test.npz",allow_pickle=False) as data:
            row = {k:data[k][0] for k in ("start","goal","layout") if k in data.files}
        scene = Scene(spacing*index)
        BUILDERS[task](scene,row)
        montage.geoms.extend(scene.geoms)
    return montage.render((3.26,.42,.34), 3.53, 90, -29)
