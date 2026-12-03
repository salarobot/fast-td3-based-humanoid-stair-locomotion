"""Plot training curves from logs/<run>/metrics.csv and episodes.csv.

  python visualization/plot_training.py logs/run1
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2a6fdb", "#d9730d", "#2e8b57", "#6b7280"


def read_csv(path):
    import csv

    # a power loss can leave NUL bytes and a half-written last row in the log: skip them, never edit the file
    text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="replace")
    lines = text.splitlines()
    n = len(lines[0].split(","))
    rows = [r for r in csv.DictReader([lines[0]] + [ln for ln in lines[1:] if ln.count(",") == n - 1])]
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        try:
            out[key] = np.array([float({"True": 1, "False": 0}.get(v, v) if v != "" else "nan") for v in vals])
        except ValueError:
            out[key] = np.array(vals)
    return out


def rolling(x, y, window):
    """Mean over a trailing window of episodes."""
    if len(y) == 0:
        return x, y
    w = min(window, len(y))
    c = np.cumsum(np.insert(y.astype(float), 0, 0.0))
    return x[w - 1:], (c[w:] - c[:-w]) / w


def decorate(ax, title, ylabel, changes):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("environment steps (millions)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    for x in changes:
        ax.axvline(x, color=GREY, lw=0.7, ls=":", alpha=0.7)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    a = ap.parse_args(argv)
    d = Path(a.log_dir)
    m, e = read_csv(d / "metrics.csv"), read_csv(d / "episodes.csv")
    out = d / "plots"
    out.mkdir(exist_ok=True)
    x = m["env_steps"] / 1e6
    ex = e["env_steps"] / 1e6
    changes = x[1:][np.diff(m["level"]) != 0]
    probe = e["probe"] == 1
    win = 100

    def save(fig, name, note="Dotted lines: curriculum promotions."):
        fig.text(0.005, 0.003, note, fontsize=8, color=GREY)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(out / name, dpi=130)
        plt.close(fig)

    # 1 learning overview
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ax[0, 0].plot(*rolling(ex, e["return"], 300), color=BLUE, label="all environments (exploring)")
    ax[0, 0].plot(*rolling(ex[probe], e["return"][probe], 30), color=ORANGE, label="noise-free probes")
    decorate(ax[0, 0], "Training reward (episode return)", "return", changes)
    ax[0, 1].plot(*rolling(ex, e["time_s"], 300), color=BLUE, label="all")
    ax[0, 1].plot(*rolling(ex[probe], e["time_s"][probe], 30), color=ORANGE, label="probes")
    decorate(ax[0, 1], "Episode length", "seconds", changes)
    ax[1, 0].plot(*rolling(ex, e["success"], 300), color=BLUE, label="success (all)")
    ax[1, 0].plot(*rolling(ex[probe], e["success"][probe], 30), color=ORANGE, label="success (probes)")
    ax[1, 0].plot(*rolling(ex, e["fell"], 300), color=GREY, label="fall rate (all)")
    ax[1, 0].set_ylim(-0.03, 1.03)
    decorate(ax[1, 0], "Success on the level being trained (levels get harder)", "fraction", changes)
    ax[1, 1].step(x, m["level"], where="post", color=GREEN)
    names = dict(zip(m["level"].astype(int), m["level_name"]))
    ax[1, 1].set_yticks(sorted(names), [names[k] for k in sorted(names)], fontsize=8)
    decorate(ax[1, 1], "Curriculum level reached", "", changes)
    for axis in (ax[0, 0], ax[0, 1], ax[1, 0]):
        axis.legend(frameon=False, fontsize=8)
    save(fig, "1_learning_overview.png")

    # 2 losses
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))
    ax[0, 0].plot(x, m["critic_loss"], color=BLUE)
    decorate(ax[0, 0], "Critic loss (sum of two cross-entropies)", "loss", changes)
    ax[0, 1].plot(x, m["actor_loss"], color=ORANGE)
    decorate(ax[0, 1], "Actor loss (= -Q of policy actions)", "loss", changes)
    ax[1, 0].plot(x, m["target_q_max"], color=BLUE, label="max")
    ax[1, 0].plot(x, m["target_q_min"], color=ORANGE, label="min")
    ax[1, 0].legend(frameon=False, fontsize=8)
    decorate(ax[1, 0], "Target Q range in batch (support is [-10, 10])", "value", changes)
    ax[1, 1].plot(x, m["target_edge_mass"], color=BLUE, label="target mass on edge atoms")
    ax[1, 1].plot(x, m["actions_outside_unit_frac"], color=ORANGE, label="exploration actions outside [-1, 1]")
    ax[1, 1].legend(frameon=False, fontsize=8)
    decorate(ax[1, 1], "Health checks", "fraction", changes)
    save(fig, "2_losses.png")

    # 3 stair performance, only levels that have stairs
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for axis, key, title in [(ax[0], "steps_up", "Climbing: steps completed per episode"),
                             (ax[1], "steps_down", "Descending: steps completed per episode")]:
        stairs = e["num_steps"] > 0
        if key == "steps_up":
            stairs &= ~np.char.startswith(e["level_name"].astype(str), "down")
        else:
            stairs &= ~np.char.startswith(e["level_name"].astype(str), "up1") & \
                      ~np.isin(e["level_name"].astype(str), ["up3_h06", "up3_h12", "up6_h12", "up10"])
        # review/easier levels would blur the curve: show only the level being trained
        current = np.interp(ex, x, m["level"], left=m["level"][0]).round()
        stairs &= e["level"] == current
        if stairs.sum() > 5:
            axis.plot(*rolling(ex[stairs], e[key][stairs], 100), color=BLUE, label="mean steps (current level)")
            axis.plot(*rolling(ex[stairs], e["num_steps"][stairs], 100), color=GREY, ls="--", label="steps in level")
            axis.legend(frameon=False, fontsize=8)
        else:
            axis.text(0.5, 0.5, "No training episodes: the curriculum\nnever reached this kind of level",
                      ha="center", va="center", transform=axis.transAxes, fontsize=11)
        decorate(axis, title, "steps", changes)
        axis.set_xlim(0, x[-1])
    save(fig, "3_stair_performance.png")

    # 4 stability
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    for axis, key, title, unit in [
            (ax[0, 0], "mean_tilt_deg", "Torso tilt (episode mean)", "degrees"),
            (ax[0, 1], "base_roll_pitch_rate", "Base roll/pitch rate", "rad/s"),
            (ax[0, 2], "foot_slip_m_s", "Foot slip speed in contact", "m/s"),
            (ax[1, 0], "action_delta", "Joint control smoothness (action change per step)", "mean |change|"),
            (ax[1, 1], "energy_J", "Mechanical power", "W"),
            (ax[1, 2], "lin_vel_error", "Velocity tracking error", "m/s")]:
        vals = e[key] / e["time_s"] if key == "energy_J" else e[key]
        axis.plot(*rolling(ex, vals, 300), color=BLUE, label="all (exploring)")
        axis.plot(*rolling(ex[probe], vals[probe], 30), color=ORANGE, label="probes")
        decorate(axis, title, unit, changes)
    ax[0, 0].legend(frameon=False, fontsize=8)
    save(fig, "4_stability.png")

    # 5 reward terms
    keys = [k for k in m if k.startswith("r_")]
    cols = 5
    fig, ax = plt.subplots(int(np.ceil(len(keys) / cols)), cols, figsize=(16, 12))
    for axis, key in zip(ax.flat, keys):
        axis.plot(x, m[key], color=BLUE, lw=1)
        axis.set_title(key[2:], fontsize=9, loc="left")
        axis.grid(alpha=0.25)
        axis.tick_params(labelsize=7)
    for axis in ax.flat[len(keys):]:
        axis.axis("off")
    save(fig, "5_reward_terms.png", "Weighted reward per control step, averaged over environments; x = M env steps. "
         "In run cpu_2h the one-point dip near 1.9M is a logging error at resume (since fixed).")
    print("plots written to", out)


if __name__ == "__main__":
    main()
