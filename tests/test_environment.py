"""Course geometry, planner and batched environment."""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environments.g1_stairs_env import G1StairsEnv, load_env_config  # noqa: E402
from environments.stair_geometry import Course, box_array, terrain_height  # noqa: E402
from environments.stairs_environment import build_model  # noqa: E402
from training.curriculum import build_levels  # noqa: E402

CFG = load_env_config()
LEVELS = build_levels(CFG["stairs"])
FINAL = LEVELS[-1].course


@pytest.mark.parametrize("layout", ["straight", "uturn"])
def test_ten_up_and_ten_down_risers(layout):
    """Walking the route must cross exactly 10 upward and 10 downward 12 cm risers."""
    course = Course(layout=layout, num_steps=10, height=0.12)
    xy, _, _ = course.route()
    h = terrain_height(box_array(course)[None], xy[None])[0]
    jumps = np.diff(h)[np.abs(np.diff(h)) > 1e-6]
    np.testing.assert_allclose(jumps[:10], 0.12)
    np.testing.assert_allclose(jumps[10:], -0.12)
    assert len(jumps) == 20 and h[0] == 0 and h[-1] == 0 and h.max() == pytest.approx(1.2)


@pytest.mark.parametrize("level", range(len(LEVELS)))
def test_analytic_terrain_matches_mujoco_collision_geometry(level):
    course = LEVELS[level].course
    m = build_model(course)
    d = mujoco.MjData(m)
    d.qpos[2] = 20.0  # robot far above the rays
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(level)
    pts = rng.uniform([-1.0, -0.7], [6.0, 2.1], (300, 2))
    ours = terrain_height(box_array(course)[None], pts[None])[0]
    terrain = m.body("terrain").id
    for (x, y), expected in zip(pts, ours):
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(m, d, np.array([x, y, 5.0]), np.array([0, 0, -1.0]), None, 1, -1, gid)
        assert m.geom_bodyid[gid[0]] == terrain
        assert 5.0 - dist == pytest.approx(expected, abs=1e-6)


def test_uturn_route_turns_180_degrees_on_the_landing():
    xy, labels, marks = FINAL.route()
    heading = np.unwrap(np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0])))
    assert heading[0] == pytest.approx(0.0) and abs(heading[-1]) == pytest.approx(np.pi, abs=1e-6)
    turning = np.nonzero(np.abs(np.diff(heading)) > 1e-3)[0]
    on_top = terrain_height(box_array(FINAL)[None], xy[None, turning])[0]
    np.testing.assert_allclose(on_top, FINAL.top)
    assert marks["top"] < marks["turn"]


def test_batched_env_shapes_determinism_and_final_observations():
    def run():
        env = G1StairsEnv(LEVELS, 6, seed=3, fixed_level=len(LEVELS) - 1)
        obs, critic = env.reset()
        rng = np.random.default_rng(0)
        for _ in range(60):
            obs, rew, done, info = env.step(rng.uniform(-1, 1, (6, env.num_actions)))
        env.close()
        return env, obs, critic, rew, done, info

    env, obs, critic, rew, done, info = run()
    assert obs.shape == (6, env.num_obs) and info["observations"]["critic"].shape == (6, env.num_privileged_obs)
    np.testing.assert_array_equal(info["observations"]["critic"][:, : env.num_obs], obs)
    assert np.isfinite(info["observations"]["critic"]).all() and np.isfinite(rew).all()
    obs2 = run()[1]
    np.testing.assert_allclose(obs, obs2, atol=1e-5)


def test_time_limit_is_truncation_and_fall_is_not():
    env = G1StairsEnv(LEVELS, 2, seed=0, fixed_level=0, randomize=False)
    env.reset()
    env.limit_steps[:] = 5
    for _ in range(5):
        _, _, done, info = env.step(np.zeros((2, 15)))
    assert done.all() and info["time_outs"].all()
    env.state[:, 4:8] = [np.cos(0.8), 0, np.sin(0.8), 0]  # pitch about 92 degrees
    _, _, done, info = env.step(np.zeros((2, 15)))
    assert done.all() and not info["time_outs"].any()
    raw = info["observations"]["raw"]["obs"]
    assert not np.allclose(raw, env._observe(env._quantities())[0])  # raw = final obs, returned obs = after reset
    env.close()


def test_robot_state_matches_single_mujoco_simulation():
    """The multithreaded rollout must reproduce plain mj_step (no randomisation)."""
    env = G1StairsEnv(LEVELS, 1, seed=0, fixed_level=0, randomize=False)
    env.reset()
    model = env.models[0].__copy__()
    d = mujoco.MjData(model)
    mujoco.mj_setState(model, d, env.state[0], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    d.ctrl[:] = env.q0
    env.step(np.zeros((1, 15)))
    model.actuator_forcerange[:] = env.models[0].actuator_forcerange
    for _ in range(env.decim):
        mujoco.mj_step(model, d)
    np.testing.assert_allclose(env.state[0, 1:37], d.qpos, atol=1e-4)
    env.close()


@pytest.mark.parametrize("speed,expected", [(1.0, True), (0.2, False)])
def test_flat_walking_success_requires_actually_walking_but_tolerates_gait_sway(speed, expected):
    """Synthetic velocities: commanded speed plus gait-frequency sway passes; barely moving fails."""
    env = G1StairsEnv(LEVELS, 1, seed=0, fixed_level=1, randomize=False)
    env.reset()
    env.cmd[:] = [0.3, 0.0, 0.0]
    for k in range(800):
        sway = np.sin(2 * np.pi * 1.25 * k * env.dt)
        env._update_tracking({"vel_yaw": np.array([[0.3 * speed + 0.2 * sway, 0.25 * sway, 0.0]]),
                              "gyro": np.array([[0.0, 0.0, 0.9 * sway]])})
        lin, yaw = env._track_errors()
        env.stats["lin_err"] += lin
        env.stats["yaw_err"] += yaw
    moved = env.fwd_done[0] >= 0.6 * env.fwd_asked[0]
    tracked = bool(moved and env.stats["lin_err"][0] / 800 < 0.25 and env.stats["yaw_err"][0] / 800 < 0.4)
    assert tracked == expected
    env.close()


def test_stall_penalty_makes_standing_at_a_step_clearly_worse_than_walking():
    from environments.rewards import compute_rewards

    n, w = 2, CFG["reward"]
    z = lambda *s: np.zeros((n,) + s)
    state = dict(cmd=np.tile([0.45, 0.0, 0.0], (n, 1)), vel_yaw=np.array([[0.45, 0, 0], [0.0, 0, 0]]),
                 yaw_rate=z(), vel_avg=z(3), has_steps=np.ones(n), foot_clearance=z(2), clearance_target=z(2), contact=np.ones((n, 2), bool),
                 stance_target=np.ones((n, 2), bool), standing_cmd=z().astype(bool),
                 torso_up=np.tile([0, 0, 1.0], (n, 1)), gravity=np.tile([0, 0, -1.0], (n, 1)), gyro=z(3),
                 base_height=z(), nominal_height=0.0, action=z(15), last_action=z(15), torque=z(15),
                 joint_vel=z(15), limit_violation=z(), speed_violation=z(), foot_vel=z(2, 3), foot_force=z(2),
                 support_fraction=np.ones((n, 2)), bad_contacts=z(), hip_deviation=z(), waist_deviation=z(),
                 feet_lateral=np.full(n, 0.24), pose_deviation=z(), cross_track=z())
    total, terms = compute_rewards(state, w, 0.02)
    old_total, _ = compute_rewards(state, {k: v for k, v in w.items() if k != "stall"}, 0.02)
    assert terms["stall"].tolist() == [0.0, pytest.approx(-0.04)]
    assert old_total[1] / old_total[0] > 0.65     # the loophole: standing kept most of the reward
    assert total[1] / total[0] < 0.45             # now it keeps much less ...
    assert total[1] > 0                           # ... but living still pays, so falling is no escape
    print(f"stand/walk reward ratio: before {old_total[1] / old_total[0]:.2f}, after {total[1] / total[0]:.2f}")


def test_stall_penalty_is_off_on_flat_levels():
    """cpu_v2 lesson: a stall penalty on flat ground made a non-walking policy's reward negative,
    so falling early paid. It must only act on levels with steps."""
    import numpy as np
    from environments.rewards import compute_rewards
    n = 1
    z = lambda *sh: np.zeros((n,) + sh)
    w = {"stall": -2.0}
    state = dict(cmd=np.array([[0.5, 0.0, 0.0]]), vel_yaw=z(3), yaw_rate=z(), vel_avg=z(3),
                 foot_clearance=z(2), clearance_target=z(2), contact=np.ones((n, 2), bool),
                 stance_target=np.ones((n, 2), bool), standing_cmd=z(), torso_up=z(3), gravity=z(3), gyro=z(3),
                 base_height=z(), nominal_height=0.0, action=z(15), last_action=z(15), torque=z(15), joint_vel=z(15),
                 limit_violation=z(), speed_violation=z(), foot_vel=z(2, 3), foot_force=z(2),
                 support_fraction=np.ones((n, 2)), bad_contacts=z(), hip_deviation=z(), waist_deviation=z(),
                 feet_lateral=np.full(n, 0.24), pose_deviation=z(), cross_track=z())
    _, flat = compute_rewards({**state, "has_steps": np.zeros(n)}, w, 0.02)
    _, stairs = compute_rewards({**state, "has_steps": np.ones(n)}, w, 0.02)
    assert flat["stall"][0] == 0.0 and stairs["stall"][0] < 0.0


def test_viewer_decoration_never_collides_and_leaves_terrain_unchanged():
    """The fancy scenery is display only: no scenery geom collides, and the terrain boxes match the training model."""
    import mujoco
    import numpy as np
    from environments.stair_geometry import Course
    from environments.stairs_environment import build_model
    course = Course(layout="uturn", task="full", num_steps=10, height=0.12)
    plain, fancy = build_model(course), build_model(course, visual=True)
    scenery = fancy.body("scenery").id
    ids = [g for g in range(fancy.ngeom) if fancy.geom_bodyid[g] == scenery]
    assert len(ids) > 50
    assert all(fancy.geom_contype[g] == 0 and fancy.geom_conaffinity[g] == 0 for g in ids)
    for k in range(19):
        a, b = plain.geom(f"box{k}"), fancy.geom(f"box{k}")
        assert np.allclose(a.size, b.size) and np.allclose(a.pos, b.pos)
        assert a.contype == b.contype and a.conaffinity == b.conaffinity
