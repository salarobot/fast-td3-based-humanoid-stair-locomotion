"""Step counting, turn detection and success, driven by TELEPORTING the robot.

This tests the bookkeeping only. It is not evidence that the robot can walk.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environments.g1_stairs_env import SITE_TO_SOLE, G1StairsEnv, load_env_config  # noqa: E402
from environments.stair_geometry import terrain_height  # noqa: E402
from training.curriculum import build_levels  # noqa: E402

CFG = load_env_config()
LEVELS = build_levels(CFG["stairs"])


def teleport_run(level_name, stop_at=None, skip_turn=False):
    level = [lv.name for lv in LEVELS].index(level_name)
    env = G1StairsEnv(LEVELS, 1, seed=0, fixed_level=level, randomize=False, allow_mid_spawn=False)
    env.reset()
    course = LEVELS[level].course
    xy_route, _, _ = course.route()
    model = env.models[0]
    data = mujoco.MjData(model)
    bonus_total, success = 0.0, False
    k = int(round(1.0))
    path = list(range(k, len(xy_route))) + [len(xy_route) - 1] * 200
    for k in path:
        if stop_at is not None and k >= stop_at:
            k = stop_at
        xy = xy_route[k]
        ahead = xy_route[min(k + 1, len(xy_route) - 1)] - xy_route[max(k - 1, 0)]
        yaw = np.arctan2(ahead[1], ahead[0])
        mujoco.mj_resetData(model, data)
        data.qpos[7:] = env.q0
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        data.qpos[:2], data.qpos[2] = xy, 10.0
        mujoco.mj_forward(model, data)
        feet = np.stack([data.site(f"{s}_foot").xpos.copy() for s in ["left", "right"]])
        pts = feet[:, None, :2] + np.array([[dx, 0.0] for dx in (-0.09, 0.0, 0.088)])[None]
        ground = terrain_height(env.boxes[:1], pts.reshape(1, -1, 2))[0].max()
        data.qpos[2] -= feet[:, 2].min() + SITE_TO_SOLE - ground + 0.001  # 1 mm into the surface
        mujoco.mj_forward(model, data)
        mujoco.mj_getState(model, data, env.state[0], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        env.sensor[0] = data.sensordata
        env.step_count[0] += 1
        env.limit_steps[0] = 10**9
        q = env._quantities()
        env.cross_track, env.tangent_yaw = env.planner.nearest(env.level, q["base"][:, :2])
        env._update_commands(np.array([], dtype=int))
        if skip_turn:
            env.turned[:] = False
        fell, ok, _, bonus = env._events(q, np.array([False]), np.array([False]))
        bonus_total += bonus[0]
        if ok[0]:
            success = True
            break
    env.close()
    return env, success, bonus_total


@pytest.mark.parametrize("name", ["uturn10_final", "straight_roundtrip10", "uturn3"])
def test_full_round_trip_counts_every_step_and_succeeds(name):
    env, success, bonus = teleport_run(name)
    n = LEVELS[[lv.name for lv in LEVELS].index(name)].course.num_steps
    assert (env.steps_up[0], env.steps_down[0]) == (n, n)
    assert env.top_reached[0] and success
    if name.startswith("uturn"):
        assert env.turned[0]
    w = CFG["reward"]
    expected = 2 * n * w["once_new_step"] + w["once_top"] + w["once_success"] + (w["once_turn"] if env.turned[0] else 0)
    assert bonus == pytest.approx(expected)


@pytest.mark.parametrize("name", ["up10", "down10"])
def test_single_flight_levels_succeed(name):
    env, success, _ = teleport_run(name)
    assert success and env.steps_up[0] == 10
    assert env.steps_down[0] == (10 if name == "down10" else 0)


def test_stopping_halfway_is_not_success_and_pays_each_step_only_once():
    route = LEVELS[-1].course.route()[0]
    stop = int(len(route) * 0.2)
    env, success, bonus = teleport_run("uturn10_final", stop_at=stop)
    assert not success and env.steps_down[0] == 0 and 0 < env.steps_up[0] < 10
    assert bonus == pytest.approx(env.steps_up[0] * CFG["reward"]["once_new_step"])
