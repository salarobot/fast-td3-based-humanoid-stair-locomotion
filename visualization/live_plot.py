"""Live training window: re-reads logs/<run>/metrics.csv and episodes.csv every few seconds.

  python visualization/live_plot.py logs/cpu_v2            # opens a window, follows a running training
  python visualization/live_plot.py logs/cpu_v2 --every 5
Read-only: it never touches the training process.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_training import BLUE, GREY, GREEN, ORANGE, read_csv, rolling  # noqa: E402

plt.switch_backend("TkAgg")   # plot_training selects the file-only Agg backend on import


def draw(fig, axes, d):
    try:
        m, e = read_csv(d / "metrics.csv"), read_csv(d / "episodes.csv")
    except Exception:          # file being written at this moment: try again next time
        return
    if len(m["env_steps"]) < 2 or len(e["env_steps"]) < 2:
        return
    x, ex = m["env_steps"] / 1e6, e["env_steps"] / 1e6
    probe = e["probe"] == 1
    for a in axes.flat:
        a.clear()
    changes = x[1:][np.diff(m["level"]) != 0]
    names = dict(zip(m["level"].astype(int), m["level_name"]))

    def deco(a, title, ylabel=""):
        a.set_title(title, fontsize=10, loc="left")
        a.set_ylabel(ylabel)
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
        for c in changes:
            a.axvline(c, color=GREY, lw=0.7, ls=":")

    a = axes[0, 0]
    a.plot(*rolling(ex, e["return"], 300), color=BLUE, label="all (exploring)")
    if probe.sum() > 1:
        a.plot(*rolling(ex[probe], e["return"][probe], 30), color=ORANGE, label="noise-free probes")
    a.legend(frameon=False, fontsize=8)
    deco(a, "Episode return (reward alone is not success)")
    a = axes[0, 1]
    a.plot(*rolling(ex, e["success"], 300), color=BLUE, label="success (all)")
    if probe.sum() > 1:
        a.plot(*rolling(ex[probe], e["success"][probe], 24), color=ORANGE, label="success (probes, drives promotion)")
    a.plot(*rolling(ex, e["fell"], 300), color=GREY, label="falls")
    a.axhline(0.8, color=GREEN, lw=0.8, ls="--")
    a.set_ylim(-0.03, 1.03)
    a.legend(frameon=False, fontsize=8, loc="upper left")
    deco(a, "Success on the level being trained (promotion at 80%)")
    a = axes[0, 2]
    a.step(x, m["level"], where="post", color=GREEN)
    ks = sorted(names)
    a.set_yticks(ks, [names[k] for k in ks], fontsize=7)
    deco(a, "Curriculum level")
    a = axes[1, 0]
    a.plot(x, m["critic_loss"], color=BLUE, label="critic")
    a.plot(x, m["actor_loss"] / max(1.0, np.nanmax(np.abs(m["actor_loss"])) / np.nanmax(m["critic_loss"])),
           color=ORANGE, label="actor (rescaled)")
    a.legend(frameon=False, fontsize=8)
    deco(a, "Losses")
    a = axes[1, 1]
    a.plot(*rolling(ex, e["lin_vel_error"], 300), color=BLUE, label="speed error m/s")
    a.plot(*rolling(ex, e["mean_tilt_deg"] / 10, 300), color=ORANGE, label="tilt deg / 10")
    a.legend(frameon=False, fontsize=8)
    deco(a, "Tracking and stability")
    a = axes[1, 2]
    a.axis("off")
    last = e["level_name"][-1] if len(e["level_name"]) else ""
    a.text(0, 0.95, f"{x[-1]:.2f} M steps\nlevel: {names[int(m['level'][-1])]}\n"
           f"promotions: {len(changes)}\nlast update: {len(ex)} episodes logged", va="top", fontsize=12)
    fig.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    ap.add_argument("--every", type=float, default=10.0, help="refresh seconds")
    a = ap.parse_args()
    d = Path(a.log_dir)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.canvas.manager.set_window_title(f"Live training: {d.name}")
    fig.tight_layout()
    timer = fig.canvas.new_timer(interval=int(a.every * 1000))
    timer.add_callback(lambda: (draw(fig, axes, d), fig.tight_layout()))
    timer.start()
    draw(fig, axes, d)
    plt.show()


if __name__ == "__main__":
    main()
