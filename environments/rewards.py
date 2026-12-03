"""Vectorised reward. Every term is returned separately for logging."""
import numpy as np


def compute_rewards(s: dict, w: dict, dt: float):
    """s: batched state quantities prepared by G1StairsEnv. Returns (total, {term: array})."""
    sq = np.square
    contact = s["contact"]
    standing = s["standing_cmd"]
    t = {}
    # task
    t["track_lin_vel"] = np.exp(-sq(s["cmd"][:, :2] - s["vel_yaw"][:, :2]).sum(1) / 0.15)
    # yaw rate averaged over one gait cycle (instantaneous gyro swings +-0.4 rad/s with every step and
    # hid a steady turning error in run cpu_2h), plus a small instantaneous part
    t["track_yaw_rate"] = (0.8 * np.exp(-sq(s["cmd"][:, 2] - s["vel_avg"][:, 2]) / 0.06)
                           + 0.2 * np.exp(-sq(s["cmd"][:, 2] - s["yaw_rate"]) / 0.25))
    t["feet_phase"] = np.exp(-sq(s["foot_clearance"] - s["clearance_target"]).sum(1) / 0.004)
    t["contact_schedule"] = (contact == s["stance_target"]).mean(1)
    t["alive"] = np.ones(len(contact))
    # balance
    t["orientation"] = sq(s["torso_up"][:, :2]).sum(1) + 0.5 * sq(s["gravity"][:, :2]).sum(1)
    t["ang_vel_xy"] = sq(s["gyro"][:, :2]).sum(1)
    t["lin_vel_z"] = sq(s["vel_yaw"][:, 2])
    t["base_height"] = sq(np.clip(s["base_height"] - s["nominal_height"], -0.3, 0.3))
    # smoothness and effort
    t["action_rate"] = sq(s["action"] - s["last_action"]).sum(1)
    t["torque"] = sq(s["torque"]).sum(1)
    t["energy"] = np.abs(s["torque"] * s["joint_vel"]).sum(1)
    t["joint_vel"] = sq(s["joint_vel"]).sum(1)
    t["joint_limit"] = s["limit_violation"]
    t["speed_limit"] = s["speed_violation"]
    # feet
    t["feet_slip"] = (np.linalg.norm(s["foot_vel"][..., :2], axis=-1) * contact).sum(1)
    t["edge_placement"] = ((1.0 - s["support_fraction"]) * contact).sum(1)
    t["impact"] = np.clip(s["foot_force"] - 600.0, 0.0, 600.0).sum(1)
    t["collision"] = s["bad_contacts"]
    # posture; hip yaw/roll are free to move more while a turn is commanded
    t["hip_deviation"] = s["hip_deviation"] * (1.0 - 0.7 * np.clip(np.abs(s["cmd"][:, 2]), 0, 1))
    t["waist_deviation"] = s["waist_deviation"]
    t["feet_proximity"] = np.clip(0.17 - s["feet_lateral"], 0.0, None)
    t["stand_still"] = s["pose_deviation"] * standing
    t["cross_track"] = sq(s["cross_track"])

    # shortfall against a commanded forward speed: closes the "stand in front of the step" loophole.
    # Uses only quantities in the critic observation (command and current velocity).
    cmd_vx = s["cmd"][:, 0]
    walking = cmd_vx > 0.1
    # Only on levels with steps (where the waiting loophole was found). On flat ground, with a policy that
    # cannot walk yet, this term made every step net-negative, so falling early paid (run cpu_v2).
    t["stall"] = np.where(walking, np.clip(1.0 - s["vel_yaw"][:, 0] / np.where(walking, cmd_vx, 1.0), 0.0, 1.0), 0.0) \
        * s["has_steps"]

    # a term missing from the weights (older checkpoint configs) counts as zero
    weighted = {k: w.get(k, 0.0) * v * dt for k, v in t.items()}
    total = sum(weighted.values())
    return total, weighted
