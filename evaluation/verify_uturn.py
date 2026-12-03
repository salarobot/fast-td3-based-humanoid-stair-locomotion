"""Independent check of the U-turn course from raw simulator state (not the environment's own success flag).

For each noise-free episode it records base position and heading every control step and reports whether the
robot climbed to the top height, rotated by about 180 degrees on the landing, came down to ground height in the
other lane, and what happened at the end. Run: python evaluation/verify_uturn.py <checkpoint> [--level uturn10_final]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.fast_td3.agent import DeterministicPolicy  # noqa: E402
from environments.g1_stairs_env import G1StairsEnv  # noqa: E402
from training.curriculum import build_levels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--level", default="uturn10_final")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    torch.set_num_threads(2)
    policy = DeterministicPolicy(a.checkpoint)
    cfg = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["env_cfg"]
    levels = build_levels(cfg["stairs"])
    idx = [lv.name for lv in levels].index(a.level)
    course = levels[idx].course
    n = a.episodes
    env = G1StairsEnv(levels, n, cfg=cfg, seed=a.seed, fixed_level=idx, randomize=False, allow_mid_spawn=False,
                      init_jitter=True)
    obs, _ = env.reset()
    traj = [[] for _ in range(n)]
    done = np.zeros(n, bool)
    result = {}
    ground = np.zeros(n)
    while len(result) < n:
        s = env.state
        # state layout: [time, qpos(nq), qvel(nv)]; base qpos = x y z qw qx qy qz
        qpos = s[:, 1:1 + env.nq]
        yaw = np.arctan2(2 * (qpos[:, 3] * qpos[:, 6] + qpos[:, 4] * qpos[:, 5]),
                         1 - 2 * (qpos[:, 5] ** 2 + qpos[:, 6] ** 2))
        for i in range(n):
            if not done[i]:
                traj[i].append((qpos[i, 0], qpos[i, 1], qpos[i, 2], yaw[i]))
        obs, _, _, info = env.step(policy(obs))
        for ep in info["episodes"]:
            i = ep["env"]
            if not done[i]:
                done[i] = True
                result[i] = ep
    env.close()
    top = course.num_steps * course.height
    print(f"level {a.level}: {course.num_steps} steps of {course.height * 100:.0f} cm, top height {top:.2f} m")
    rows = []
    for i in range(n):
        t = np.array(traj[i])
        z0 = t[0, 2]
        rise = t[:, 2].max() - z0
        yaw = np.unwrap(t[:, 3])
        turn = yaw.max() - yaw[0] if abs(yaw.max() - yaw[0]) > abs(yaw.min() - yaw[0]) else yaw.min() - yaw[0]
        end_drop = t[-1, 2] - z0
        # the heading while at the top: change between arriving and leaving the top
        at_top = t[:, 2] > z0 + 0.85 * top
        if at_top.any():
            k0, k1 = np.nonzero(at_top)[0][[0, -1]]
            top_turn = np.degrees(abs(yaw[k1] - yaw[k0]))
            top_time = (k1 - k0) * env.dt
            lane_shift = abs(t[k1, 1] - t[k0, 1])
        else:
            top_turn, top_time, lane_shift = float("nan"), 0.0, float("nan")
        ep = result[i]
        rows.append((rise, np.degrees(turn), top_turn, lane_shift, end_drop, bool(ep["success"]), bool(ep["fell"]),
                     ep.get("time_s", np.nan)))
    r = np.array(rows, float)
    print("ep  max_rise  total_yaw_change  yaw_change_at_top  lateral_shift_at_top  final_height_vs_start  success  fell  time")
    for i, row in enumerate(rows):
        print(f"{i:2d}  {row[0]:6.2f} m  {row[1]:9.0f} deg  {row[2]:12.0f} deg  {row[3]:12.2f} m  {row[4]:14.2f} m  "
              f"{row[5]!s:7} {row[6]!s:5} {row[7]:.1f}s")
    ok = (r[:, 0] > 0.9 * top) & (np.abs(r[:, 2]) > 150) & (np.abs(r[:, 4]) < 0.05) & (r[:, 5] == 1)
    print(f"\nindependent check (reached top, turned >150 deg while on top, back at start height, env success): "
          f"{int(ok.sum())}/{n}")


if __name__ == "__main__":
    main()
