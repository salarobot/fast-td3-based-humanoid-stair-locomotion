"""Course geometry: boxes, analytic terrain height and the reference route.

Counting convention: a flight of N steps has N risers. Going up, the N-th riser
ends on the landing surface. Going down, the N-th riser ends on the ground.
"""
from dataclasses import dataclass, replace

import numpy as np

MAX_BOXES = 20
ROUTE_DS = 0.05
# route segment labels
APPROACH, CLIMB, LANDING, DESCEND, FINISH = range(5)


@dataclass(frozen=True)
class Course:
    layout: str = "flat"        # flat | straight | uturn
    task: str = "full"          # full | up (end on landing) | down (start on landing)
    num_steps: int = 0
    height: float = 0.0
    depth: float = 0.30
    width: float = 1.2
    landing_length: float = 1.6
    lane_separation: float = 1.4
    approach: float = 0.8

    def __post_init__(self):
        if self.layout not in ("flat", "straight", "uturn") or self.task not in ("full", "up", "down"):
            raise ValueError(f"bad course {self.layout}/{self.task}")
        if self.layout != "flat" and not 1 <= self.num_steps <= 10:
            raise ValueError("num_steps must be 1..10")

    with_ = replace

    @property
    def top(self) -> float:
        return self.num_steps * self.height

    @property
    def x_top(self) -> float:
        """x of the N-th (last upward) riser."""
        return self.approach + (self.num_steps - 1) * self.depth

    @property
    def x_landing_end(self) -> float:
        return self.x_top + self.landing_length

    def boxes(self) -> list:
        """Solid boxes as (xmin, xmax, ymin, ymax, ztop); each extends down to z=0."""
        if self.layout == "flat":
            return []
        w, d, h, n = self.width / 2, self.depth, self.height, self.num_steps
        out = [(self.approach + k * d, self.approach + (k + 1) * d, -w, w, (k + 1) * h) for k in range(n - 1)]
        y_far = (self.lane_separation + w) if self.layout == "uturn" else w
        out.append((self.x_top, self.x_landing_end, -w, y_far, self.top))
        if self.task == "up":
            return out
        if self.layout == "straight":
            x = self.x_landing_end
            out += [(x + k * d, x + (k + 1) * d, -w, w, (n - 1 - k) * h) for k in range(n - 1)]
        else:  # parallel flight, descending towards -x; its first riser is at x_top
            c = self.lane_separation
            out += [(self.x_top - (k + 1) * d, self.x_top - k * d, c - w, c + w, (n - 1 - k) * h)
                    for k in range(n - 1)]
        return out

    def route(self):
        """Reference polyline resampled at ROUTE_DS, labels, and named arc lengths."""
        if self.layout == "flat":
            pts, labels = [(0.0, 0.0), (1.0, 0.0)], [APPROACH]
            marks = {}
        else:
            xt, d, n = self.x_top, self.depth, self.num_steps
            pts, labels = [(0.0, 0.0), (self.approach - 0.1, 0.0)], [APPROACH]
            pts.append((xt + 0.35, 0.0)); labels.append(CLIMB)
            marks = {"top": self._length(pts)}
            if self.task == "up":
                pts.append((xt + 0.8, 0.0)); labels.append(LANDING)
            elif self.layout == "straight":
                x = self.x_landing_end
                pts.append((x - 0.35, 0.0)); labels.append(LANDING)
                marks["turn"] = self._length(pts)
                end = x + (n - 1) * d
                pts.append((end + 0.2, 0.0)); labels.append(DESCEND)
                pts.append((end + 0.8, 0.0)); labels.append(FINISH)
            else:
                c, r = self.lane_separation, self.lane_separation / 2
                cx = xt + 0.6
                pts.append((cx, 0.0)); labels.append(LANDING)
                for a in np.linspace(-np.pi / 2, np.pi / 2, 25)[1:]:
                    pts.append((cx + r * np.cos(a), r + r * np.sin(a))); labels.append(LANDING)
                pts.append((xt + 0.25, c)); labels.append(LANDING)  # straighten before descending
                marks["turn"] = self._length(pts)
                end = xt - (n - 1) * d
                pts.append((end - 0.2, c)); labels.append(DESCEND)
                pts.append((end - 0.8, c)); labels.append(FINISH)
        pts = np.asarray(pts, dtype=float)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s_vertex = np.concatenate([[0.0], np.cumsum(seg)])
        s = np.arange(0.0, s_vertex[-1] + 1e-9, ROUTE_DS)
        xy = np.stack([np.interp(s, s_vertex, pts[:, k]) for k in range(2)], axis=1)
        lab = np.asarray(labels)[np.clip(np.searchsorted(s_vertex, s, side="right") - 1, 0, len(labels) - 1)]
        return xy, lab.astype(int), marks

    @staticmethod
    def _length(pts) -> float:
        return float(np.linalg.norm(np.diff(np.asarray(pts), axis=0), axis=1).sum())


def box_array(course: Course) -> np.ndarray:
    """(MAX_BOXES, 5) array; unused rows are empty (zero height, unreachable)."""
    arr = np.tile(np.array([1e6, 1e6 + 1, 1e6, 1e6 + 1, 0.0]), (MAX_BOXES, 1))
    boxes = course.boxes()
    if boxes:
        arr[: len(boxes)] = boxes
    return arr


def terrain_height(boxes: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """boxes (N, MAX_BOXES, 5), xy (N, P, 2) -> surface height (N, P)."""
    x, y = xy[..., 0, None], xy[..., 1, None]
    b = boxes[:, None, :, :]
    inside = (x >= b[..., 0]) & (x <= b[..., 1]) & (y >= b[..., 2]) & (y <= b[..., 3])
    return np.where(inside, b[..., 4], 0.0).max(axis=-1)
