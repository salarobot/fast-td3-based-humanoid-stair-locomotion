"""Curriculum: ordered levels grouped into the seven stages of the brief.

All levels share one reward function and one observation layout, so replay data
from earlier levels stays valid. Promotion uses the success rate of noise-free
"probe" environments, never reward.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from environments.stair_geometry import Course


@dataclass(frozen=True)
class Level:
    name: str
    stage: int
    course: Course
    commands: str = "route"        # zero | random | route
    mid_spawn_prob: float = 0.0    # training only: some episodes start on the landing, facing down


def build_levels(stairs: dict) -> list:
    base = dict(depth=stairs["step_depth"], width=stairs["width"], landing_length=stairs["landing_length"],
                lane_separation=stairs["lane_separation"], approach=stairs["approach"])
    H = stairs["step_height"]
    N = stairs["num_steps"]

    def c(layout, task, n, h):
        return Course(layout=layout, task=task, num_steps=n, height=h, **base)

    cm = lambda h: int(round(h * 100))
    # stage 1-2: standing, then straight walking, then turning, then mixed commands (finer than cpu_2h:
    # that run could walk but never learned to turn, because turning was only part of one mixed level)
    L = [Level("stand", 1, Course(), "zero"), Level("walk_fwd", 2, Course(), "forward"),
         Level("turn_flat", 2, Course(), "turn"), Level("walk_flat", 2, Course(), "random")]
    # stage 3: one step, in 3 cm increments (cpu_2h jumped 4 -> 8 -> 12 cm and stalled at 12)
    L += [Level(f"up1_h{cm(h):02d}", 3, c("straight", "up", 1, h)) for h in (0.03, 0.06, 0.09, H)]
    # stage 4: several steps, low then full height
    L += [Level("up3_h06", 4, c("straight", "up", 3, 0.06)), Level(f"up3_h{cm(H):02d}", 4, c("straight", "up", 3, H)),
          Level(f"up6_h{cm(H):02d}", 4, c("straight", "up", 6, H))]
    L += [Level(f"up{N}", 5, c("straight", "up", N, H))]
    L += [Level("down1_low", 6, c("straight", "down", 1, 0.06)), Level("down1", 6, c("straight", "down", 1, H)),
          Level("down3", 6, c("straight", "down", 3, H)), Level("down6", 6, c("straight", "down", 6, H)),
          Level(f"down{N}", 6, c("straight", "down", N, H))]
    # stage 7: straight round trip (intermediate milestone), then the required U-turn
    L += [Level("straight_roundtrip3", 7, c("straight", "full", 3, H), mid_spawn_prob=0.25),
          Level(f"straight_roundtrip{N}", 7, c("straight", "full", N, H), mid_spawn_prob=0.25),
          Level("uturn_low", 7, c("uturn", "full", 1, 0.04), mid_spawn_prob=0.25),
          Level("uturn3", 7, c("uturn", "full", 3, H), mid_spawn_prob=0.25),
          Level("uturn6", 7, c("uturn", "full", 6, H), mid_spawn_prob=0.25),
          Level(f"uturn{N}_final", 7, c("uturn", "full", N, H), mid_spawn_prob=0.25)]
    return L


class Curriculum:
    def __init__(self, levels, promote_at=0.8, min_episodes=24, review_fraction=0.2, start=0):
        self.levels = levels
        self.promote_at, self.min_episodes, self.review_fraction = promote_at, min_episodes, review_fraction
        self.level = start
        self.window = deque(maxlen=min_episodes)
        self.history = []  # promotions: {iteration, from, to, success_rate}

    def sample(self, rng, probe: bool) -> int:
        """Level index for a new episode. Probes always measure the current level."""
        if probe or self.level == 0 or rng.random() > self.review_fraction:
            return self.level
        return int(rng.integers(0, self.level))

    def record(self, episode: dict, iteration: int):
        """Only noise-free probe episodes from the normal start count toward promotion."""
        if not episode["probe"] or episode["mid_spawn"] or episode["level"] != self.level:
            return
        self.window.append(bool(episode["success"]))
        if len(self.window) == self.min_episodes and self.success_rate() >= self.promote_at:
            if self.level + 1 < len(self.levels):
                self.history.append({"iteration": iteration, "from": self.levels[self.level].name,
                                     "to": self.levels[self.level + 1].name, "success_rate": self.success_rate()})
                self.level += 1
                self.window.clear()

    def success_rate(self) -> float:
        return float(np.mean(self.window)) if self.window else 0.0

    def state_dict(self):
        return {"level": self.level, "window": list(self.window), "history": list(self.history)}

    def load_state_dict(self, state):
        self.level = state["level"]
        self.window = deque(state["window"], maxlen=self.min_episodes)
        self.history = list(state["history"])
