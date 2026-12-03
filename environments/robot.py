"""G1 model constants and compiled-model construction."""
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/unitree_g1"
ROBOT_CFG = yaml.safe_load((ROOT / "configurations/robot_config.yaml").read_text())

LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
# SDK motor order (verified against G1JointIndex in phase2_robot_model/make_tables.py)
JOINT_NAMES = ([f"left_{j}_joint" for j in LEG] + [f"right_{j}_joint" for j in LEG]
               + [f"waist_{j}_joint" for j in ["yaw", "roll", "pitch"]]
               + [f"left_{j}_joint" for j in ARM] + [f"right_{j}_joint" for j in ARM])
NJ = len(JOINT_NAMES)
NA = ROBOT_CFG["controlled_joints"]


def group_of(joint: str) -> str:
    return joint.replace("left_", "").replace("right_", "").replace("_joint", "")


def per_joint(key: str) -> np.ndarray:
    return np.array([ROBOT_CFG["joints"][group_of(j)][key] for j in JOINT_NAMES], dtype=float)


def default_pose() -> np.ndarray:
    q = per_joint("default")
    for i, j in enumerate(JOINT_NAMES):
        if ROBOT_CFG["joints"][group_of(j)].get("mirror") and j.startswith("right_"):
            q[i] = -q[i]
    return q


def mjcf_path(variant: str) -> Path:
    return ASSETS / "mjcf" / f"g1_{variant.replace('_rev_', '_rev')}.xml"
