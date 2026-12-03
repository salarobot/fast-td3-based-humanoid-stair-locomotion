"""Batched G1 stair environment on CPU MuJoCo (multithreaded C rollout).

Interface follows the wrapper used by the official FastTD3 code:
  reset() -> (obs, critic_obs)
  step(actions) -> (obs, rewards, dones, infos)
    infos["time_outs"], infos["observations"]["critic"],
    infos["observations"]["raw"]["obs" / "critic_obs"]  (true final obs, before auto-reset)

critic_obs = [obs, privileged extras]. The actor never receives true base linear
velocity, contacts, forces, CoM or centre of pressure.

Note: MuJoCo sensors are evaluated before the last integration substep, so
sensor-derived quantities lag joint state by one physics step (5 ms).
"""
import copy

import mujoco
import numpy as np
import yaml
from mujoco import rollout

from .rewards import compute_rewards
from .robot import NA, NJ, ROOT, ROBOT_CFG, default_pose, per_joint
from .route_planner import RoutePlanner
from .stair_geometry import APPROACH, CLIMB, DESCEND, FINISH, LANDING, box_array, terrain_height
from .stairs_environment import FEET, build_model, sensor_slices

SOLE_SAMPLES = np.array([(x, y) for x in (-0.09, 0.0, 0.088) for y in (-0.028, 0.0, 0.028)])  # about the foot site
SITE_TO_SOLE = 0.002     # the foot site sits 2 mm below the collision sole
N_EXTRA_ROUTE = 12
FLAT_KINDS = ("random", "forward", "turn")   # flat-ground command generators
TRACKING_WINDOW_S = 0.8    # one gait cycle at 1.25 Hz


def load_env_config(path=None) -> dict:
    return yaml.safe_load((path or ROOT / "configurations/environment_config.yaml").read_text())


def quat_to_mat(q):
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def to_yaw_frame(vec, yaw):
    """Rotate world vectors (N, ..., 2|3) into the heading frame."""
    c, s = np.cos(yaw), np.sin(yaw)
    shape = (len(yaw),) + (1,) * (vec.ndim - 2)
    c, s = c.reshape(shape), s.reshape(shape)
    out = vec.copy()
    out[..., 0] = c * vec[..., 0] + s * vec[..., 1]
    out[..., 1] = -s * vec[..., 0] + c * vec[..., 1]
    return out


class G1StairsEnv:
    asymmetric_obs = True
    num_actions = NA

    def __init__(self, levels, num_envs, cfg=None, curriculum=None, seed=0, randomize=True,
                 variant=None, num_probes=0, fixed_level=None, auto_reset=True, allow_mid_spawn=True,
                 init_jitter=None):
        self.cfg = cfg or load_env_config()
        self.levels, self.curriculum, self.num_envs = levels, curriculum, num_envs
        self.randomize, self.num_probes, self.fixed_level = randomize, num_probes, fixed_level
        self.auto_reset, self.allow_mid_spawn = auto_reset, allow_mid_spawn
        # start-pose variation; on by default with randomisation, can be used on its own
        self.init_jitter = randomize if init_jitter is None else init_jitter
        self.variant = variant or ROBOT_CFG["variant"]
        self.rng = np.random.default_rng(seed)
        sim = self.cfg["sim"]
        self.sim, self.decim = sim, sim["control_decimation"]
        self.dt = sim["timestep"] * self.decim
        self.dr = self.cfg["domain_randomization"]
        self.threads = sim["threads"]

        self.q0 = default_pose()
        self.scale = per_joint("scale")[:NA]
        self.effort = per_joint("effort")
        self.vmax = per_joint("vmax")
        self.derate = ROBOT_CFG["speed_derate_start"]

        self.scan_pts = np.array([(x, y) for x in self.cfg["observation"]["scan_x"]
                                  for y in self.cfg["observation"]["scan_y"]])
        self.history = self.cfg["observation"]["history"]
        self.frame_dim = 3 + 3 + 3 + 4 + 3 * NA
        self.num_obs = self.frame_dim * self.history + len(self.scan_pts)
        self.n_extra = (3 + 1 + 3 + 3 + 2 * NA + 2 + 6 + 6 + 6 + 3 + 3 + 4 + len(self.scan_pts)
                        + N_EXTRA_ROUTE + 3 + 7 + 3)
        self.num_privileged_obs = self.num_obs + self.n_extra

        self._base_models, self._params = {}, {}
        probe = self._model(0, 0)
        self.slices = sensor_slices(probe)
        self.state_size = mujoco.mj_stateSize(probe, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.nq, self.nv = probe.nq, probe.nv
        self.base_height0 = self._standing_height(probe)
        self.datas = [mujoco.MjData(probe) for _ in range(self.threads)]
        self.scratch = mujoco.MjData(probe)
        self.runner = rollout.Rollout(nthread=self.threads)

        courses = [lv.course for lv in levels]
        self.planner = RoutePlanner(courses, self.cfg["planner"], num_envs, self.dt)
        self.level_boxes = np.stack([box_array(c) for c in courses])
        N = num_envs
        self.models = [None] * N
        self.model_key = [None] * N
        self.state = np.zeros((N, self.state_size))
        self.sensor = np.zeros((N, probe.nsensordata))
        z = lambda *s: np.zeros((N,) + s)
        self.level = np.zeros(N, dtype=int)
        self.boxes = z(*self.level_boxes.shape[1:])
        self.action, self.last_action = z(NA), z(NA)
        self.cmd = z(3)
        self.phase = z(2)
        self.frames = z(self.history, self.frame_dim)
        self.scan_offset = z()
        self.pose_bias = z(3)
        self.step_count = z().astype(int)
        self.limit_steps = z().astype(int)
        self.next_push = z()
        self.cmd_timer = z()
        self.steps_up, self.steps_down = z().astype(int), z().astype(int)
        self.top_reached, self.turned = z().astype(bool), z().astype(bool)
        self.stand_time = z()
        self.mid_spawn = z().astype(bool)
        self.probe_mask = np.arange(N) < num_probes
        self.stats = {k: z() for k in ["ret", "tilt", "tilt_max", "slip", "smooth", "energy", "lin_err",
                                       "yaw_err", "speed_viol", "base_wobble"]}
        # velocity and command averaged over about one gait cycle, for tracking-based success
        self.vel_avg, self.cmd_avg = z(3), z(3)
        self.fwd_asked, self.fwd_done = z(), z()
        # per-environment physics variant parameters (for the critic)
        self.env_params = z(7)
        self.joint_offset = z(NA)
        self.delay = z().astype(bool)
        self.strength = z() + 1.0

    # ------------------------------------------------------------------ models
    def _sample_params(self):
        d, u = self.dr, self.rng.uniform
        if not self.randomize:
            return dict(friction=self.cfg["stairs"]["friction"], mass=1.0, payload=0.0, strength=1.0,
                        gain=1.0, armature=1.0, jfric=1.0, height_jitter=0.0)
        return dict(friction=u(*d["friction"]), mass=u(*d["mass_scale"]), payload=u(*d["torso_payload"]),
                    strength=u(*d["motor_strength"]), gain=u(*d["gain_scale"]),
                    armature=u(*d["armature_scale"]), jfric=u(*d["joint_friction_scale"]),
                    height_jitter=u(-1, 1) * d["step_height_jitter"])

    def _model(self, level, slot):
        """Compiled physics variant `slot` of a curriculum level (cached)."""
        key = (level, slot)
        if key in self._base_models:
            return self._base_models[key]
        p = self._sample_params()
        course = self.levels[level].course
        if course.layout != "flat" and p["height_jitter"]:
            course = course.with_(height=course.height + p["height_jitter"])
        m = build_model(course, self.variant, self.sim, p["friction"])
        if self.randomize:
            per_body = self.rng.uniform(0.97, 1.03, m.nbody)
            m.body_mass[:] *= p["mass"] * per_body
            m.body_inertia[:] *= (p["mass"] * per_body)[:, None]
            m.body_mass[m.body("torso_link").id] += p["payload"]
            m.actuator_gainprm[:, 0] *= p["gain"]
            m.actuator_biasprm[:, 1:3] *= p["gain"]
            m.dof_armature[6:] *= p["armature"]
            m.dof_frictionloss[6:] *= p["jfric"]
            mujoco.mj_setConst(m, mujoco.MjData(m))
        self._base_models[key] = m
        self._params[key] = (p, course)
        return m

    def _standing_height(self, m):
        d = mujoco.MjData(m)
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = [0, 0, 1.0], [1, 0, 0, 0], self.q0
        mujoco.mj_forward(m, d)
        sole = min(d.site(f"{f}_foot").xpos[2] for f in FEET) + SITE_TO_SOLE
        return 1.0 - sole

    # ------------------------------------------------------------------ reset
    def reset(self):
        self._reset_ids(np.arange(self.num_envs))
        obs, critic = self._observe(self._quantities())
        return obs.copy(), critic.copy()

    def _spawn(self, level_id, mid):
        course = self.levels[level_id].course
        if course.layout != "flat" and (course.task == "down" or mid):
            if course.layout == "straight":
                return np.array([course.x_landing_end - 0.6, 0.0]), 0.0, course.top
            return np.array([course.x_top + 0.45, course.lane_separation]), np.pi, course.top
        return np.array([0.0, 0.0]), 0.0, 0.0

    def _reset_ids(self, ids):
        if len(ids) == 0:
            return
        spawns = np.zeros((len(ids), 2))
        for k, i in enumerate(ids):
            if self.fixed_level is not None:
                level = self.fixed_level
            elif self.curriculum is not None:
                level = self.curriculum.sample(self.rng, bool(self.probe_mask[i]))
            else:
                level = 0
            lv = self.levels[level]
            mid = bool(self.allow_mid_spawn and not self.probe_mask[i] and lv.mid_spawn_prob
                       and self.rng.random() < lv.mid_spawn_prob)
            slot = int(self.rng.integers(self.dr["pool_per_level"])) if self.randomize else 0
            base = self._model(level, slot)
            if self.model_key[i] != (level, slot):
                self.models[i], self.model_key[i] = copy.copy(base), (level, slot)
            params, course = self._params[(level, slot)]
            self.level[i], self.mid_spawn[i] = level, mid
            self.boxes[i] = box_array(course)
            xy, yaw, z_floor = self._spawn(level, mid)
            if z_floor > 0:
                z_floor = course.top
            n = self.init_jitter
            xy = xy + (self.rng.uniform(-0.08, 0.08, 2) if n else 0)
            yaw = yaw + (self.rng.uniform(-0.15, 0.15) if n else 0.0)
            if lv.commands in FLAT_KINDS and n:
                yaw = self.rng.uniform(-np.pi, np.pi)
            spawns[k] = xy
            d = self.scratch
            mujoco.mj_resetData(self.models[i], d)
            d.qpos[:2], d.qpos[2] = xy, z_floor + self.base_height0 + 0.005
            d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            d.qpos[7:] = self.q0
            if n:
                d.qpos[7:7 + NA] += self.rng.uniform(-0.04, 0.04, NA)
                d.qvel[:6] = self.rng.uniform(-0.05, 0.05, 6)
            n = self.randomize
            d.ctrl[:] = self.q0
            mujoco.mj_forward(self.models[i], d)
            mujoco.mj_getState(self.models[i], d, self.state[i], mujoco.mjtState.mjSTATE_FULLPHYSICS)
            self.sensor[i] = d.sensordata

            self.strength[i] = params["strength"]
            self.delay[i] = n and self.rng.random() < self.dr["action_delay_prob"]
            self.joint_offset[i] = self.rng.uniform(-1, 1, NA) * self.dr["joint_offset"] if n else 0.0
            self.env_params[i] = [params["friction"], params["mass"], params["payload"] / 1.0,
                                  params["strength"], params["gain"], float(self.delay[i]),
                                  params["height_jitter"] * 100]
            self.scan_offset[i] = self.rng.normal(0, self.dr["noise"]["scan_offset"]) if n else 0.0
            self.pose_bias[i] = 0.0
            if n:
                nz = self.dr["noise"]
                self.pose_bias[i] = [self.rng.normal(0, nz["pose_xy"]), self.rng.normal(0, nz["pose_xy"]),
                                     self.rng.normal(0, nz["pose_yaw"])]
            self.next_push[i] = self.rng.uniform(*self.dr["push_interval_s"]) / self.dt
            self.limit_steps[i] = self._time_limit(level)
            course_top = course.num_steps
            self.steps_up[i] = course_top if (course.task == "down" or mid) else 0
            self.top_reached[i] = course.task == "down" or mid
            self.turned[i] = False
        self.planner.reset(ids, self.level[ids], spawns)
        for a in [self.action, self.last_action, self.cmd, self.step_count, self.steps_down, self.stand_time,
                  self.cmd_timer, self.vel_avg, self.cmd_avg, self.fwd_asked, self.fwd_done] + list(self.stats.values()):
            a[ids] = 0
        self.phase[ids] = [0.0, np.pi]
        self._update_commands(ids, only=ids)
        q = self._quantities()
        self.frames[ids] = self._frame(q, ids)[:, None, :]

    def _time_limit(self, level):
        lv = self.levels[level]
        if lv.commands == "zero":
            return int(8.0 / self.dt)
        if lv.commands in FLAT_KINDS:
            return int(16.0 / self.dt)
        p = self.cfg["planner"]
        length = self.planner.length[level] * 0.05
        return int((length / (p["speed"] * 0.55) + p["landing_pause_s"] + p["success_stand_s"] + 6.0) / self.dt)

    # ------------------------------------------------------------------ commands
    def _update_commands(self, ids, only=None):
        """Update commands. Random commands are resampled for `ids` and expired timers.
        With `only`, just those environments are touched (used at reset)."""
        active = np.ones(self.num_envs, dtype=bool)
        if only is not None:
            active = np.isin(np.arange(self.num_envs), only)
        kinds = np.array([self.levels[v].commands for v in self.level])
        self.cmd[active & (kinds == "zero")] = 0.0
        resample = np.zeros(self.num_envs, dtype=bool)
        resample[ids] = True
        resample |= self.cmd_timer <= 0
        resample &= active
        for i in np.nonzero(resample & np.isin(kinds, FLAT_KINDS))[0]:
            r = self.rng.random()
            vx, wz = self.rng.uniform(0.2, 0.7), self.rng.uniform(-0.8, 0.8)
            if kinds[i] == "forward":                # straight walking only, some standing
                wz = 0.0
                if r < 0.1:
                    vx = 0.0
            elif kinds[i] == "turn":                 # mostly turning, with and without forward motion
                wz = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.3, 0.8)
                vx = 0.0 if r < 0.4 else self.rng.uniform(0.15, 0.45)
            elif r < 0.1:
                vx, wz = 0.0, 0.0                    # stand
            elif r < 0.25:
                vx, wz = 0.0, np.sign(wz) * max(abs(wz), 0.4)  # turn in place
            elif r < 0.55:
                wz = 0.0
            self.cmd[i] = [vx, 0.0, wz]
            self.cmd_timer[i] = self.rng.uniform(4.0, 7.0)
        route = active & (kinds == "route")
        if route.any():
            quat = self.state[:, 4:8]
            R = quat_to_mat(quat)
            yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
            xy = self.state[:, 1:3]
            noise = self.randomize
            est_xy = xy + self.pose_bias[:, :2] * noise
            est_yaw = yaw + self.pose_bias[:, 2] * noise
            cmd = self.planner.command(self.level, est_xy, est_yaw, route)
            self.cmd[route] = cmd[route]

    # ------------------------------------------------------------------ derived quantities
    def _quantities(self):
        S, sd = self.state, self.sensor
        sl = self.slices
        qpos = S[:, 1:1 + self.nq]
        qvel = S[:, 1 + self.nq:1 + self.nq + self.nv]
        R = quat_to_mat(qpos[:, 3:7])
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        base = qpos[:, :3]
        stack = lambda prefix: np.stack([sd[:, sl[f"{prefix}_{f}"]] for f in FEET], axis=1)
        foot_pos, foot_vel, foot_x, foot_z = stack("pos"), stack("vel"), stack("xaxis"), stack("zaxis")
        contact_raw = stack("c_foot")                          # found, force(3), pos(3)
        foot_force = np.linalg.norm(contact_raw[..., 1:4], axis=-1)
        contact = (contact_raw[..., 0] > 0) & (foot_force > 5.0)

        fyaw = np.arctan2(foot_x[..., 1], foot_x[..., 0])
        c, s = np.cos(fyaw)[..., None], np.sin(fyaw)[..., None]
        sx, sy = SOLE_SAMPLES[:, 0], SOLE_SAMPLES[:, 1]
        samples = np.stack([foot_pos[..., 0, None] + c * sx - s * sy,
                            foot_pos[..., 1, None] + s * sx + c * sy], axis=-1)   # (N, 2, 9, 2)
        N = self.num_envs
        h_samples = terrain_height(self.boxes, samples.reshape(N, 18, 2)).reshape(N, 2, 9)
        under = h_samples.max(axis=2)
        support_fraction = (h_samples > under[..., None] - 0.02).mean(axis=2)

        heading = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
        ahead = terrain_height(self.boxes, foot_pos[..., :2] + 0.17 * heading[:, None, :])
        base_ground = terrain_height(self.boxes, base[:, None, :2])[:, 0]

        world_pts = np.repeat(base[:, None, :2], len(self.scan_pts), axis=1)
        cy, sy_ = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        world_pts = world_pts + np.stack([cy * self.scan_pts[:, 0] - sy_ * self.scan_pts[:, 1],
                                          sy_ * self.scan_pts[:, 0] + cy * self.scan_pts[:, 1]], axis=-1)
        scan = np.clip(base[:, 2:3] - terrain_height(self.boxes, world_pts) - self.base_height0, -0.5, 0.5)

        return dict(qpos=qpos, qvel=qvel, R=R, yaw=yaw, base=base, gravity=-R[:, 2, :],
                    gyro=sd[:, sl["gyro"]], torso_up=sd[:, sl["torso_up"]], com=sd[:, sl["com"]],
                    comvel=sd[:, sl["comvel"]], foot_pos=foot_pos, foot_vel=foot_vel, foot_z=foot_z,
                    contact=contact, contact_raw=contact_raw, foot_force=foot_force, under=under,
                    ahead=ahead, support_fraction=support_fraction, base_ground=base_ground, scan=scan,
                    vel_yaw=to_yaw_frame(qvel[:, :3], yaw))

    def _standing_cmd(self):
        return np.abs(self.cmd).sum(1) < 0.05

    def _phase_features(self):
        ph = np.where(self._standing_cmd()[:, None], np.pi, self.phase)
        return np.concatenate([np.sin(ph), np.cos(ph)], axis=1)

    def _frame(self, q, ids):
        """One actor proprioception frame (noisy when randomisation is on)."""
        nz = self.dr["noise"]

        def noisy(x, amp):
            return x + self.rng.uniform(-amp, amp, x.shape) if self.randomize else x

        parts = [noisy(q["gyro"][ids], nz["gyro"]) * 0.25,
                 noisy(q["gravity"][ids], nz["gravity"]),
                 self.cmd[ids] * [2.0, 2.0, 1.0],
                 self._phase_features()[ids],
                 noisy(q["qpos"][ids, 7:7 + NA] - self.q0[:NA] + self.joint_offset[ids], nz["joint_pos"]),
                 noisy(q["qvel"][ids, 6:6 + NA], nz["joint_vel"]) * 0.05,
                 self.action[ids]]
        return np.concatenate(parts, axis=1)

    def _observe(self, q):
        nz = self.dr["noise"]
        scan = q["scan"]
        if self.randomize:
            scan = scan + self.scan_offset[:, None] + self.rng.uniform(-nz["scan"], nz["scan"], scan.shape)
            scan = np.where(self.rng.random(scan.shape) < nz["scan_dropout"], 0.0, scan)
        obs = np.concatenate([self.frames.reshape(self.num_envs, -1), scan * 4.0], axis=1).astype(np.float32)

        yaw, base = q["yaw"], q["base"]
        rel_foot = to_yaw_frame(q["foot_pos"] - base[:, None, :], yaw)
        mid = q["foot_pos"].mean(axis=1)
        cop = np.where(q["contact"][..., None], q["contact_raw"][..., 4:6] - q["foot_pos"][..., :2], 0.0)
        course_ids = self.level
        cross, tangent = self._cross, self._tangent
        err = np.arctan2(np.sin(tangent - yaw), np.cos(tangent - yaw))
        label = self.planner.label(course_ids)
        n_steps = np.array([max(self.levels[v].course.num_steps, 1) for v in self.level])
        route = np.stack([*(label == k for k in (APPROACH, CLIMB, LANDING, DESCEND, FINISH)),
                          self.planner.progress() / (self.planner.length[course_ids] * 0.05),
                          cross, np.sin(err), np.cos(err), self.stand_time / 2.0,
                          self.steps_up / n_steps, self.steps_down / n_steps], axis=1)
        course_feat = np.array([[self.levels[v].course.height * 8, self.levels[v].course.num_steps / 10,
                                 {"flat": 0.0, "straight": 0.5, "uturn": 1.0}[self.levels[v].course.layout]]
                                for v in self.level])
        extra = np.concatenate([
            q["vel_yaw"] * 2.0, (base[:, 2] - q["base_ground"] - self.base_height0)[:, None] * 5,
            q["gyro"] * 0.25, q["gravity"],
            q["qpos"][:, 7:7 + NA] - self.q0[:NA], q["qvel"][:, 6:6 + NA] * 0.05,
            q["contact"], (q["contact_raw"][..., 1:4] / 300.0).reshape(self.num_envs, 6),
            (rel_foot * 2).reshape(self.num_envs, 6), to_yaw_frame(q["foot_vel"], yaw).reshape(self.num_envs, 6),
            to_yaw_frame(q["com"] - mid, yaw) * 3, to_yaw_frame(q["comvel"], yaw) * 2,
            to_yaw_frame(cop, yaw).reshape(self.num_envs, 4) * 10, self.vel_avg * 2.0,
            q["scan"] * 4.0, route, course_feat, self.env_params], axis=1).astype(np.float32)
        assert extra.shape[1] == self.n_extra, (extra.shape, self.n_extra)
        return obs, np.concatenate([obs, extra], axis=1)

    @property
    def _cross(self):
        return self.__dict__.get("cross_track", np.zeros(self.num_envs))

    @property
    def _tangent(self):
        return self.__dict__.get("tangent_yaw", np.zeros(self.num_envs))

    # ------------------------------------------------------------------ step
    def _apply_speed_limits(self):
        qd = self.state[:, 1 + self.nq + 6:1 + self.nq + self.nv]
        span = (1.0 - self.derate) * self.vmax
        pos = np.clip((self.vmax - qd) / span, 0.0, 1.0)
        neg = np.clip((self.vmax + qd) / span, 0.0, 1.0)
        avail = self.effort * self.strength[:, None]
        ranges = np.stack([-avail * neg, avail * pos], axis=-1)
        for i, m in enumerate(self.models):
            m.actuator_forcerange[:] = ranges[i]

    def step(self, actions):
        actions = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
        self.last_action[:] = self.action
        self.action[:] = actions
        applied = np.where(self.delay[:, None], self.last_action, self.action)
        ctrl = np.tile(self.q0, (self.num_envs, 1))
        ctrl[:, :NA] += applied * self.scale + self.joint_offset

        if self.randomize and self.dr["push_velocity"]:
            push = (self.step_count >= self.next_push) & (np.array([v for v in self.level]) > 0)
            for i in np.nonzero(push)[0]:
                a, mag = self.rng.uniform(0, 2 * np.pi), self.rng.uniform(0.1, self.dr["push_velocity"])
                self.state[i, 1 + self.nq:3 + self.nq] += mag * np.array([np.cos(a), np.sin(a)])
                self.next_push[i] += self.rng.uniform(*self.dr["push_interval_s"]) / self.dt

        self._apply_speed_limits()
        control = np.repeat(ctrl[:, None, :], self.decim, axis=1)
        states, sensors = self.runner.rollout(self.models, self.datas, self.state, control, nstep=self.decim)
        self.state[:] = states[:, -1]
        self.sensor[:] = sensors[:, -1]
        bad_state = ~np.isfinite(self.state).all(axis=1) | (np.abs(self.state).max(axis=1) > 1e4)
        if bad_state.any():          # diverged simulation: sanitise and terminate as a fall
            self.state[bad_state] = np.nan_to_num(self.state[bad_state], nan=0, posinf=0, neginf=0).clip(-1e3, 1e3)
            self.sensor[bad_state] = 0.0
        self.step_count += 1
        self.cmd_timer -= self.dt

        q = self._quantities()
        levels = self.level
        self.cross_track, self.tangent_yaw = self.planner.nearest(levels, q["base"][:, :2])
        flat = np.array([self.levels[v].course.layout == "flat" for v in levels])
        self.cross_track = np.where(flat, 0.0, self.cross_track)
        self.tangent_yaw = np.where(flat, q["yaw"], self.tangent_yaw)

        self._update_tracking(q)      # averages first: the turning reward and the critic use them
        reward, terms = self._reward(q)
        fell, success, timeout, bonus = self._events(q, bad_state, flat)
        reward = reward + bonus
        done = fell | success | timeout
        truncated = (success | timeout) & ~fell       # success bootstraps: finishing never forfeits value
        self._accumulate(q, reward)

        # advance gait clock and commands, then observe
        self.phase = np.mod(self.phase + 2 * np.pi * self.cfg["gait"]["frequency"] * self.dt + np.pi,
                            2 * np.pi) - np.pi
        self._update_commands(np.array([], dtype=int))
        frame = self._frame(q, np.arange(self.num_envs))
        self.frames = np.concatenate([self.frames[:, 1:], frame[:, None, :]], axis=1)
        obs, critic = self._observe(q)
        final_obs, final_critic = obs.copy(), critic.copy()

        episodes = [self._episode_record(i, fell[i], success[i]) for i in np.nonzero(done)[0]]
        if self.auto_reset and done.any():
            ids = np.nonzero(done)[0]
            self._reset_ids(ids)
            q2 = self._quantities()
            self.cross_track[ids], self.tangent_yaw[ids] = 0.0, q2["yaw"][ids]
            new_obs, new_critic = self._observe(q2)
            obs[ids], critic[ids] = new_obs[ids], new_critic[ids]
        infos = {"time_outs": truncated.astype(np.int64),
                 "observations": {"critic": critic, "raw": {"obs": final_obs, "critic_obs": final_critic}},
                 "episodes": episodes, "reward_terms": {k: float(v.mean()) for k, v in terms.items()}}
        return obs, reward.astype(np.float32), done.astype(np.int64), infos

    def _swing_targets(self, q):
        """Stance/swing schedule and sole-clearance targets relative to the step surfaces."""
        standing = self._standing_cmd()
        phase = self.phase
        swing = (phase > 0) & ~standing[:, None]          # each foot swings for half a cycle
        height = self.cfg["gait"]["swing_height"] * np.sin(np.clip(phase, 0, np.pi))
        target = np.where(swing, height, 0.0)
        # a swinging foot must clear the higher of the surface below and just ahead
        reference = np.where(swing, np.maximum(q["under"], q["ahead"]), q["under"])
        clearance = q["foot_pos"][..., 2] + SITE_TO_SOLE - reference
        return clearance, target, ~swing

    def _reward(self, q):
        clearance, target, stance = self._swing_targets(q)
        contact = q["contact"]
        n_contact = contact.sum(1)
        support = np.where(n_contact > 0,
                           (q["under"] * contact).sum(1) / np.maximum(n_contact, 1), q["base_ground"])
        qj = q["qpos"][:, 7:7 + NA]
        qd = q["qvel"][:, 6:6 + NA]
        m = self.models[0]
        lo, hi = m.jnt_range[1:1 + NA].T
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.95
        torque = np.stack([self.sensor[:, self.slices[f"frc_{m.joint(1 + k).name}"].start] for k in range(NA)], 1)
        flag = lambda name: (self.sensor[:, self.slices[name].start] > 0).astype(float)
        bad = sum(flag(f"c_{g}_{s}") for g in ("shin", "thigh", "arm") for s in FEET)
        feet_rel = to_yaw_frame(q["foot_pos"] - q["base"][:, None, :], q["yaw"])
        dev = qj - self.q0[:NA]
        s = dict(cmd=self.cmd, vel_yaw=q["vel_yaw"], yaw_rate=q["gyro"][:, 2], foot_clearance=clearance,
                 clearance_target=target, contact=contact, stance_target=stance,
                 standing_cmd=self._standing_cmd(), torso_up=q["torso_up"], gravity=q["gravity"],
                 gyro=q["gyro"], base_height=q["base"][:, 2] - support,
                 nominal_height=self.base_height0 - 0.01, action=self.action, last_action=self.last_action,
                 torque=torque, joint_vel=qd,
                 limit_violation=np.clip(np.abs(qj - mid) - half, 0, None).sum(1),
                 speed_violation=np.clip(np.abs(qd) - self.vmax[:NA], 0, None).sum(1),
                 foot_vel=q["foot_vel"], foot_force=q["foot_force"], support_fraction=q["support_fraction"],
                 bad_contacts=bad, hip_deviation=np.abs(dev[:, [1, 2, 7, 8]]).sum(1),
                 waist_deviation=np.square(dev[:, 12:15]).sum(1),
                 feet_lateral=np.abs(feet_rel[:, 0, 1] - feet_rel[:, 1, 1]),
                 pose_deviation=np.abs(dev).sum(1), cross_track=self.cross_track,
                 vel_avg=self.vel_avg,
                 has_steps=np.array([self.levels[v].course.num_steps > 0 for v in self.level], float))
        return compute_rewards(s, self.cfg["reward"], self.dt)

    def _update_tracking(self, q):
        """Pelvis velocity oscillates with every step, so tracking is judged on averages."""
        blend = self.dt / TRACKING_WINDOW_S
        velocity = np.concatenate([q["vel_yaw"][:, :2], q["gyro"][:, 2:3]], axis=1)
        self.vel_avg += blend * (velocity - self.vel_avg)
        self.cmd_avg += blend * (self.cmd - self.cmd_avg)
        walking = self.cmd[:, 0] > 0.1
        self.fwd_asked += np.where(walking, self.cmd[:, 0], 0.0)
        self.fwd_done += np.where(walking, q["vel_yaw"][:, 0], 0.0)

    def _track_errors(self):
        lin = np.linalg.norm(self.cmd_avg[:, :2] - self.vel_avg[:, :2], axis=1)
        return lin, np.abs(self.cmd_avg[:, 2] - self.vel_avg[:, 2])

    def _events(self, q, bad_state, flat):
        w, term = self.cfg["reward"], self.cfg["termination"]
        N = self.num_envs
        courses = [self.levels[v].course for v in self.level]
        n_steps = np.array([c.num_steps for c in courses])
        heights = np.array([self._params[self.model_key[i]][1].height for i in range(N)])
        task = np.array([c.task for c in courses])
        label = self.planner.label(self.level)
        bonus = np.zeros(N)

        # Step counting: a foot in contact with most of its sole on the tread, resting on it.
        stable = q["contact"] & (q["support_fraction"] >= 0.65) & \
            (np.abs(q["foot_pos"][..., 2] + SITE_TO_SOLE - q["under"]) < 0.04)
        safe_h = np.where(heights > 0, heights, 1.0)[:, None]
        level_idx = np.rint(q["under"] / safe_h).astype(int)
        going_up = ~self.top_reached & ~flat & np.isin(label, [APPROACH, CLIMB, LANDING])
        up_now = np.where(stable, level_idx, 0).max(axis=1)
        up_now = np.where(going_up, np.minimum(up_now, n_steps), 0)
        gain_up = np.clip(up_now - self.steps_up, 0, None)
        self.steps_up += gain_up
        down_allowed = self.top_reached & ~flat & (task != "up") & (self.steps_up >= n_steps)
        lowest = np.where(stable, level_idx, n_steps[:, None]).min(axis=1)
        down_now = np.where(down_allowed, np.clip(n_steps - lowest, 0, n_steps), 0)
        gain_down = np.clip(down_now - self.steps_down, 0, None)
        self.steps_down += gain_down
        bonus += w["once_new_step"] * (gain_up + gain_down)

        on_top = (~self.top_reached) & ~flat & (self.steps_up >= n_steps) & \
            (stable & (level_idx == n_steps[:, None])).all(axis=1)
        self.top_reached |= on_top
        bonus += w["once_top"] * on_top
        turn_done = (~self.turned) & self.top_reached & np.array([c.layout == "uturn" for c in courses]) & \
            (self.planner.progress() >= self.planner.mark_turn[self.level] - 0.1) & \
            (np.cos(q["yaw"] - np.pi) > 0.85)
        self.turned |= turn_done
        bonus += w["once_turn"] * turn_done

        ground = q["base_ground"]
        sd, sl = self.sensor, self.slices
        trunk_contact = (sd[:, sl["c_pelvis"].start] > 0) | (sd[:, sl["c_torso"].start] > 0)
        fell = (bad_state | (q["torso_up"][:, 2] < term["max_tilt_cos"])
                | (q["base"][:, 2] - ground < term["min_base_height"]) | trunk_contact
                | (~flat & (self.cross_track > term["max_cross_track"])))

        # standing still and upright at the goal
        speed = np.linalg.norm(q["qvel"][:, :2], axis=1)
        calm = (speed < 0.2) & (q["torso_up"][:, 2] > 0.95) & q["contact"].all(axis=1)
        need_up = (self.steps_up >= n_steps) & self.top_reached
        complete = np.where(task == "up", need_up, need_up & (self.steps_down >= n_steps))
        uturn_ok = np.array([c.layout != "uturn" for c in courses]) | self.turned | self.mid_spawn | (task == "down")
        at_goal = ~flat & self.planner.at_goal(self.level) & complete & uturn_ok & calm & ~fell
        self.stand_time = np.where(at_goal, self.stand_time + self.dt, 0.0)
        success = at_goal & (self.stand_time >= self.cfg["planner"]["success_stand_s"])

        timeout = (self.step_count >= self.limit_steps) & ~success & ~fell
        # flat levels succeed by surviving the episode while following commands
        kinds = np.array([self.levels[v].commands for v in self.level])
        steps = np.maximum(self.step_count, 1)
        lin_now, yaw_now = self._track_errors()
        lin_err = (self.stats["lin_err"] + lin_now) / steps
        yaw_err = (self.stats["yaw_err"] + yaw_now) / steps
        # walking must really cover ground: at least 60% of the commanded forward speed
        # defaults are the values used by the cpu_2h run, whose saved config has no flat_success block
        fs = self.cfg.get("flat_success", {"lin_error": 0.25, "yaw_error": 0.4, "min_forward_ratio": 0.6})
        moved = self.fwd_done >= fs["min_forward_ratio"] * self.fwd_asked
        tracked = np.where(kinds == "zero", lin_err < 0.15,
                           (lin_err < fs["lin_error"]) & (yaw_err < fs["yaw_error"]) & moved)
        flat_success = flat & timeout & tracked
        success = success | flat_success
        timeout = timeout & ~flat_success
        bonus += w["once_success"] * (success & ~flat) + w["once_fall"] * fell
        return fell, success, timeout, bonus

    def _accumulate(self, q, reward):
        st = self.stats
        tilt = np.degrees(np.arccos(np.clip(q["torso_up"][:, 2], -1, 1)))
        st["ret"] += reward
        st["tilt"] += tilt
        st["tilt_max"] = np.maximum(st["tilt_max"], tilt)
        st["slip"] += (np.linalg.norm(q["foot_vel"][..., :2], axis=-1) * q["contact"]).sum(1) * 0.5
        st["smooth"] += np.abs(self.action - self.last_action).mean(1)
        torque_cols = [self.slices[f"frc_{self.models[0].joint(1 + k).name}"].start for k in range(NA)]
        power = np.abs(self.sensor[:, torque_cols] * q["qvel"][:, 6:6 + NA]).sum(1)
        st["energy"] += power * self.dt
        lin_now, yaw_now = self._track_errors()
        st["lin_err"] += lin_now
        st["yaw_err"] += yaw_now
        st["speed_viol"] += (np.abs(q["qvel"][:, 6:6 + NA]) > self.vmax[:NA]).any(1)
        st["base_wobble"] += np.linalg.norm(q["gyro"][:, :2], axis=1)

    def _episode_record(self, i, fell, success):
        n = max(int(self.step_count[i]), 1)
        st = self.stats
        course = self.levels[self.level[i]].course
        return {"env": int(i), "level": int(self.level[i]), "level_name": self.levels[self.level[i]].name,
                "probe": bool(self.probe_mask[i]), "mid_spawn": bool(self.mid_spawn[i]),
                "success": bool(success), "fell": bool(fell), "return": float(st["ret"][i]),
                "length": n, "time_s": n * self.dt, "num_steps": course.num_steps,
                "steps_up": int(self.steps_up[i]), "steps_down": int(self.steps_down[i]),
                "reached_top": bool(self.top_reached[i]), "turned": bool(self.turned[i]),
                "mean_tilt_deg": float(st["tilt"][i] / n), "max_tilt_deg": float(st["tilt_max"][i]),
                "base_roll_pitch_rate": float(st["base_wobble"][i] / n),
                "foot_slip_m_s": float(st["slip"][i] / n), "action_delta": float(st["smooth"][i] / n),
                "energy_J": float(st["energy"][i]), "lin_vel_error": float(st["lin_err"][i] / n),
                "yaw_rate_error": float(st["yaw_err"][i] / n),
                "speed_limit_violation_frac": float(st["speed_viol"][i] / n)}

    def close(self):
        self.runner.close()


__all__ = ["G1StairsEnv", "load_env_config", "NJ"]
