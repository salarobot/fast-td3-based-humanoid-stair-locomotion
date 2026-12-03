"""Compose the generated G1 MJCF with a stair course into a MuJoCo model.

Collision bits: terrain (1, 0); leg geoms (2, 1|2); other robot geoms (4, 1).
So every robot geom touches terrain, legs touch legs, and arm/torso self-contacts
are not simulated.
"""
import mujoco
import numpy as np

from .robot import ASSETS, JOINT_NAMES, NA, mjcf_path
from .stair_geometry import MAX_BOXES, Course, box_array

LEG_BODIES = ("hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
FEET = ["left", "right"]
# name -> (robot body or subtree attribute, body name)
CONTACT_GROUPS = {
    "c_foot_left": ("body1", "left_ankle_roll_link"), "c_foot_right": ("body1", "right_ankle_roll_link"),
    "c_pelvis": ("body1", "pelvis"), "c_torso": ("body1", "torso_link"),
    "c_shin_left": ("body1", "left_knee_link"), "c_shin_right": ("body1", "right_knee_link"),
    "c_thigh_left": ("body1", "left_hip_yaw_link"), "c_thigh_right": ("body1", "right_hip_yaw_link"),
    "c_arm_left": ("subtree1", "left_shoulder_pitch_link"), "c_arm_right": ("subtree1", "right_shoulder_pitch_link"),
}


def sensor_xml() -> str:
    s = ['<gyro name="gyro" site="imu_in_pelvis"/>', '<velocimeter name="linvel" site="imu_in_pelvis"/>',
         '<framezaxis name="torso_up" objtype="body" objname="torso_link"/>',
         '<subtreecom name="com" body="pelvis"/>', '<subtreelinvel name="comvel" body="pelvis"/>']
    for f in FEET:
        s += [f'<framepos name="pos_{f}" objtype="site" objname="{f}_foot"/>',
              f'<framexaxis name="xaxis_{f}" objtype="site" objname="{f}_foot"/>',
              f'<framezaxis name="zaxis_{f}" objtype="site" objname="{f}_foot"/>',
              f'<framelinvel name="vel_{f}" objtype="site" objname="{f}_foot"/>']
    s += [f'<contact name="{n}" {attr}="{body}" body2="terrain" data="found force pos" reduce="netforce"/>'
          for n, (attr, body) in CONTACT_GROUPS.items()]
    s += [f'<actuatorfrc name="frc_{j}" actuator="{j}"/>' for j in JOINT_NAMES[:NA]]
    return "<sensor>" + "".join(s) + "</sensor>"


def build_model(course: Course, variant="mode_15", sim=None, friction=1.0, visual=False, paper=False) -> mujoco.MjModel:
    sim = sim or {"timestep": 0.005, "solver_iterations": 10, "ls_iterations": 10}
    spec = mujoco.MjSpec.from_file(str(mjcf_path(variant)))
    spec.meshdir = str(ASSETS / "meshes")
    for geom in list(spec.geoms):
        if geom.contype == 0 and geom.conaffinity == 0:  # visual only
            if not visual:
                spec.delete(geom)
            continue
        body = geom.parent.name
        is_leg = any(body.endswith(f"{b}_link") for b in LEG_BODIES)
        geom.contype, geom.conaffinity = (2, 3) if is_leg else (4, 1)
        geom.friction = [friction, 0.005, 0.0001]
        if visual:
            geom.group = 3
    if not visual:
        for mesh in list(spec.meshes):
            spec.delete(mesh)

    terrain = spec.worldbody.add_body(name="terrain")
    terrain.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                     contype=1, conaffinity=0, density=0, friction=[friction, 0.005, 0.0001], rgba=[0.35, 0.4, 0.45, 1])
    for k, (x0, x1, y0, y1, top) in enumerate(box_array(course)):
        used = top > 1e-6
        half = [(x1 - x0) / 2, (y1 - y0) / 2, top / 2] if used else [0.05, 0.05, 0.05]
        pos = [(x0 + x1) / 2, (y0 + y1) / 2, top / 2] if used else [-50.0 - k, -50.0, -5.0]
        shade = 0.55 + 0.1 * (k % 2)
        terrain.add_geom(name=f"box{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=pos,
                         contype=1 if used else 0, conaffinity=0, density=0, friction=[friction, 0.005, 0.0001],
                         rgba=[shade, shade * 0.9, shade * 0.75, 1])
    if visual:
        spec.worldbody.add_light(pos=[2, -2, 5], dir=[-0.3, 0.3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                                 diffuse=[0.5, 0.5, 0.5], specular=[0.0, 0.0, 0.0], castshadow=False)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
        from visualization.scenery import decorate    # display only; never used for training physics
        decorate(spec, course, paper)
    spec.compile()
    xml = spec.to_xml().replace("</mujoco>", sensor_xml() + "</mujoco>")
    model = mujoco.MjModel.from_xml_string(xml)
    o = model.opt
    o.timestep, o.iterations, o.ls_iterations = sim["timestep"], sim["solver_iterations"], sim["ls_iterations"]
    o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return model


def sensor_slices(model: mujoco.MjModel) -> dict:
    return {model.sensor(i).name: slice(int(model.sensor_adr[i]), int(model.sensor_adr[i] + model.sensor_dim[i]))
            for i in range(model.nsensor)}


assert MAX_BOXES >= 19
