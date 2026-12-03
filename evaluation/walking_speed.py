"""Measure actually achieved speed and turn rate for FIXED commands on flat ground (no noise).

  python evaluation/walking_speed.py checkpoints/<run>/latest.pt
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.fast_td3.agent import DeterministicPolicy  # noqa: E402
from environments.g1_stairs_env import G1StairsEnv, load_env_config  # noqa: E402
from training.curriculum import build_levels  # noqa: E402

COMMANDS = [(0.0, 0.0), (0.3, 0.0), (0.5, 0.0), (0.7, 0.0), (0.0, 0.6), (0.0, -0.6), (0.35, 0.6), (0.35, -0.6)]


def main(checkpoint, seconds=12.0):
    policy = DeterministicPolicy(checkpoint)
    levels = build_levels(load_env_config()["stairs"])
    rows = []
    for vx, wz in COMMANDS:
        env = G1StairsEnv(levels, 8, seed=3, fixed_level=1, randomize=False, init_jitter=True, auto_reset=False)
        env._update_commands = lambda ids, only=None: env.cmd.__setitem__(slice(None), [vx, 0.0, wz])
        obs, _ = env.reset()
        alive = np.ones(8, bool)
        for k in range(int(seconds / env.dt)):
            if k == int(2.0 / env.dt):  # measure after a 2 s start-up
                start_xy, turned, last_yaw = env.state[:, 1:3].copy(), np.zeros(8), env._quantities()["yaw"]
                path_forward = np.zeros(8)
            obs, _, done, _ = env.step(policy(obs))
            alive &= ~done.astype(bool)
            if k >= int(2.0 / env.dt):
                q = env._quantities()
                turned += np.angle(np.exp(1j * (q["yaw"] - last_yaw)))
                last_yaw = q["yaw"]
                path_forward += q["vel_yaw"][:, 0] * env.dt
        span = seconds - 2.0
        row = {"cmd_vx": vx, "cmd_yaw_rate": wz, "upright": int(alive.sum()), "of": 8}
        if alive.any():
            row.update(actual_vx=float(path_forward[alive].mean() / span),
                       actual_yaw_rate=float(turned[alive].mean() / span),
                       net_displacement_m=float(np.linalg.norm(env.state[:, 1:3] - start_xy, axis=1)[alive].mean()))
        rows.append(row)
        print("command vx %.2f yaw %+.2f -> upright %d/8, actual vx %.2f m/s, yaw rate %+.2f rad/s, moved %.2f m in %.0f s" % (
            vx, wz, row["upright"], row.get("actual_vx", np.nan), row.get("actual_yaw_rate", np.nan),
            row.get("net_displacement_m", np.nan), span))
        env.close()
    out = ROOT / "logs" / Path(checkpoint).parent.name / "walking_speed.json"
    out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
