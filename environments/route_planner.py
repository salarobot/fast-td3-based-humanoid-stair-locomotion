"""High-level route guidance. Output is ONLY (forward speed, lateral speed=0, yaw rate).

It never produces joint targets, footsteps or pose overrides: all movement,
including the 180 degree turn, is the policy's job.
"""
import numpy as np

from .stair_geometry import ROUTE_DS, LANDING

BACK, AHEAD = 6, 20  # search window in route samples; stops jumps between parallel lanes


class RoutePlanner:
    def __init__(self, courses: list, cfg: dict, num_envs: int, dt: float):
        self.cfg, self.dt = cfg, dt
        routes = [c.route() for c in courses]
        self.length = np.array([len(r[0]) for r in routes])
        size = self.length.max()
        pad = lambda a: np.concatenate([a, np.repeat(a[-1:], size - len(a), axis=0)])
        self.xy = np.stack([pad(r[0]) for r in routes])
        self.labels = np.stack([pad(r[1]) for r in routes])
        self.mark_top = np.array([r[2].get("top", np.inf) for r in routes])
        self.mark_turn = np.array([r[2].get("turn", np.inf) for r in routes])
        self.idx = np.zeros(num_envs, dtype=int)
        self.pause = np.zeros(num_envs)
        self.paused_done = np.zeros(num_envs, dtype=bool)

    def reset(self, ids, course_ids, start_xy):
        full = self.xy[course_ids]
        self.idx[ids] = np.linalg.norm(full - start_xy[:, None, :], axis=-1).argmin(axis=1)
        self.pause[ids] = 0.0
        # an episode that starts on or beyond the landing does not pause there
        self.paused_done[ids] = self.idx[ids] * ROUTE_DS >= self.mark_top[course_ids] - 0.1

    def nearest(self, course_ids, xy):
        """Advance progress within a local window. Returns (cross_track, tangent_yaw)."""
        window = np.clip(self.idx[:, None] + np.arange(-BACK, AHEAD + 1), 0, self.length[course_ids, None] - 1)
        pts = self.xy[course_ids[:, None], window]
        dist = np.linalg.norm(pts - xy[:, None, :], axis=-1)
        best = dist.argmin(axis=1)
        rows = np.arange(len(xy))
        self.idx = window[rows, best]
        i0 = np.minimum(self.idx, self.length[course_ids] - 2)
        tangent = self.xy[course_ids, i0 + 1] - self.xy[course_ids, i0]
        return dist[rows, best], np.arctan2(tangent[:, 1], tangent[:, 0])

    def progress(self):
        return self.idx * ROUTE_DS

    def label(self, course_ids):
        return self.labels[course_ids, self.idx]

    def at_goal(self, course_ids):
        return self.idx >= self.length[course_ids] - 4

    def command(self, course_ids, xy, yaw, active):
        """Commands from the (possibly noisy) estimated pose `xy`, `yaw`.

        Pause timers advance only for environments in the boolean mask `active`.
        """
        cfg = self.cfg
        look = np.minimum(self.idx + int(cfg["lookahead"] / ROUTE_DS), self.length[course_ids] - 1)
        target = self.xy[course_ids, look]
        end = self.xy[course_ids, self.length[course_ids] - 1]
        prev = self.xy[course_ids, self.length[course_ids] - 6]
        # beyond the last point keep aiming along the final direction
        beyond = look >= self.length[course_ids] - 1
        target = np.where(beyond[:, None], end + (end - prev) * 3, target)
        want = np.arctan2(target[:, 1] - xy[:, 1], target[:, 0] - xy[:, 0])
        err = np.arctan2(np.sin(want - yaw), np.cos(want - yaw))
        wz = np.clip(cfg["yaw_gain"] * err, -cfg["max_yaw_rate"], cfg["max_yaw_rate"])
        vx = cfg["speed"] * np.clip(np.cos(err), 0.0, 1.0)
        vx = np.where(self.label(course_ids) == LANDING, vx * 0.7, vx)

        # stabilise once on reaching the landing
        arrive = active & (~self.paused_done) & (self.progress() >= self.mark_top[course_ids] - 0.05)
        self.pause[arrive] = cfg["landing_pause_s"]
        self.paused_done |= arrive
        paused = self.pause > 0
        self.pause = np.where(active, np.maximum(self.pause - self.dt, 0.0), self.pause)
        stop = paused | self.at_goal(course_ids)
        return np.stack([np.where(stop, 0.0, vx), np.zeros_like(vx), np.where(stop, 0.0, wz)], axis=1)
