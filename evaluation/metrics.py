"""Aggregate per-episode records into the evaluation metrics of the brief."""
import numpy as np


def wilson(successes: int, n: int, z: float = 1.96):
    """95% Wilson score interval for a success rate."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise(episodes: list, task: str, layout: str) -> dict:
    n = len(episodes)
    mean = lambda key: float(np.mean([e[key] for e in episodes]))
    ok = [e for e in episodes if e["success"]]
    out = {"episodes": n, "success_rate": len(ok) / n, "success_ci95": wilson(len(ok), n),
           "falls": int(sum(e["fell"] for e in episodes)),
           "timeouts": int(sum(not e["fell"] and not e["success"] for e in episodes)),
           "mean_reward": mean("return"), "mean_episode_time_s": mean("time_s"),
           "mean_completion_time_s": float(np.mean([e["time_s"] for e in ok])) if ok else None,
           "torso_tilt_mean_deg": mean("mean_tilt_deg"), "torso_tilt_max_deg": mean("max_tilt_deg"),
           "base_roll_pitch_rate_rad_s": mean("base_roll_pitch_rate"), "foot_slip_m_s": mean("foot_slip_m_s"),
           "action_change_per_step": mean("action_delta"),
           "mean_power_W": float(np.mean([e["energy_J"] / e["time_s"] for e in episodes])),
           "lin_vel_error_m_s": mean("lin_vel_error"), "yaw_rate_error_rad_s": mean("yaw_rate_error"),
           "speed_limit_violation_frac": mean("speed_limit_violation_frac")}
    if layout != "flat":
        steps = episodes[0]["num_steps"]
        out["num_steps"] = steps
        if task != "down":
            climbed = sum(e["steps_up"] >= steps for e in episodes)
            out.update(climb_success_rate=climbed / n, climb_ci95=wilson(climbed, n),
                       mean_steps_up=mean("steps_up"), max_steps_up=max(e["steps_up"] for e in episodes))
        if task != "up":
            descended = sum(e["steps_down"] >= steps for e in episodes)
            out.update(descend_success_rate=descended / n, descend_ci95=wilson(descended, n),
                       mean_steps_down=mean("steps_down"), max_steps_down=max(e["steps_down"] for e in episodes))
        if layout == "uturn" and task == "full":
            out["turn_completed_rate"] = float(np.mean([e["turned"] for e in episodes]))
    return out
