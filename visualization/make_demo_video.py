"""Build the demo video (1080p, no audio) from the trained policy and the logs.

  python visualization/make_demo_video.py --checkpoint checkpoints/cpu_v3/latest.pt --run logs/cpu_v3 --out demo
  python visualization/make_demo_video.py ... --quick        # short layout test

Everything shown comes from files in this project: the simulation is re-run with the saved policy, the plots
and the evaluation table are read from the run folder. No audio: a talking script is in docs/demo_script.md.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from algorithms.fast_td3.agent import DeterministicPolicy  # noqa: E402
from environments.g1_stairs_env import G1StairsEnv, load_env_config  # noqa: E402
from environments.stair_geometry import APPROACH, CLIMB, DESCEND, FINISH, LANDING  # noqa: E402
from environments.stairs_environment import build_model  # noqa: E402
from training.curriculum import build_levels  # noqa: E402
from visualization.skeleton_plot import SkeletonPlot  # noqa: E402

W, H, FPS = 1920, 1080, 25
FONT, BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG, WHITE, GREY = (15, 23, 34), (240, 244, 250), (150, 162, 180)
BLUE, GOLD, GREEN, RED, ORANGE = (94, 176, 255), (255, 205, 60), (80, 200, 140), (235, 90, 90), (240, 150, 70)
PHASE_COL = {APPROACH: "#6b7280", CLIMB: "#2a6fdb", LANDING: "#d9730d", DESCEND: "#2e8b57", FINISH: "#6b7280"}


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def wrap(draw, s, f, max_w):
    lines, cur = [], ""
    for word in s.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=f) <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur]


def paragraph(draw, x, y, s, size, max_w, fill=WHITE, bold=False, gap=1.35):
    f = font(size, bold)
    for line in wrap(draw, s, f, max_w):
        draw.text((x, y), line, font=f, fill=fill)
        y += int(size * gap)
    return y


def bullets(draw, x, y, items, size, max_w, gap=22, colour=BLUE):
    for it in items:
        draw.ellipse((x, y + size * 0.42, x + size * 0.32, y + size * 0.74), fill=colour)
        y = paragraph(draw, x + size * 0.8, y, it, size, max_w - size * 0.8) + gap
    return y


def card(title=None, subtitle=None, bg=None):
    img = Image.new("RGB", (W, H), BG) if bg is None else bg.copy()
    d = ImageDraw.Draw(img)
    if title:
        d.text((90, 60), title, font=font(60, True), fill=WHITE)
        d.rectangle((90, 138, 330, 144), fill=GOLD)
    if subtitle:
        d.text((90, 160), subtitle, font=font(30), fill=GREY)
    return img, d


def mpl_array(fig):
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return arr


class Out:
    def __init__(self, path):
        self.w = imageio.get_writer(str(path), fps=FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                                    ffmpeg_params=["-crf", "18", "-preset", "medium"])
        self.n = 0

    def put(self, frame, a=1.0):
        f = np.asarray(frame)
        if a < 1.0:
            f = (f.astype(np.float32) * a).astype(np.uint8)
        self.w.append_data(f)
        self.n += 1

    def hold(self, img, seconds, fade=0.4):
        arr, n, k = np.asarray(img), int(seconds * FPS), int(fade * FPS)
        for i in range(n):
            self.put(arr, min(1.0, (i + 1) / max(k, 1), (n - i) / max(k, 1)))

    def close(self):
        self.w.close()


def fade_at(i, n, fade=0.4):
    k = int(fade * FPS)
    return min(1.0, (i + 1) / max(k, 1), (n - i) / max(k, 1))


# ---------------------------------------------------------------------------------------------- simulation
def record_episode(ckpt, level, seed=0, max_s=45.0):
    cfg = load_env_config()
    levels = build_levels(cfg["stairs"])
    idx = [lv.name for lv in levels].index(level)
    env = G1StairsEnv(levels, 1, cfg=cfg, seed=seed, fixed_level=idx, randomize=False, allow_mid_spawn=False,
                      variant="mode_15", init_jitter=False)
    policy = DeterministicPolicy(ckpt)
    obs, _ = env.reset()
    rec = {k: [] for k in ("q", "t", "label", "up", "down", "turned")}
    ep = None
    for _ in range(int(max_s / env.dt)):
        rec["q"].append(env.state[0, 1:1 + env.nq].copy())
        rec["t"].append(float(env.state[0, 0]))
        rec["label"].append(int(env.planner.label(env.level)[0]))
        rec["up"].append(int(env.steps_up[0]))
        rec["down"].append(int(env.steps_down[0]))
        rec["turned"].append(bool(env.turned[0]))
        obs, _, _, info = env.step(policy(obs))
        if info["episodes"]:
            ep = info["episodes"][0]
            break
    course = levels[idx].course
    cfg_sim, dt, nq = cfg["sim"], env.dt, env.nq
    env.close()
    rec = {k: np.array(v) for k, v in rec.items()}
    return rec, ep, course, cfg_sim, dt


def phase_text(rec, i, n):
    lab, up, down = rec["label"][i], rec["up"][i], rec["down"][i]
    if lab == APPROACH:
        return "Approaching the stairs", "Policy commands: forward speed + turn rate only"
    if lab == CLIMB:
        return f"Climbing: step {up} of {n}", "Each step is 12 cm high"
    if lab == LANDING:
        if rec["turned"][i]:
            return "Turn done: lining up with the down stairs", "180 degree U-turn learned by the policy"
        return "Landing: stabilising, then turning", "No scripted motion: the policy makes the turn"
    if lab == DESCEND:
        return f"Descending: step {down} of {n}", "Second flight, parallel to the first"
    return "Finished: standing at the bottom", "No fall"


def draw_caption(arr, main, sub, up, down, n):
    img = Image.fromarray(arr).convert("RGBA")
    w, h = img.size
    s = w / 1920.0
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bx0, by0, bx1, by1 = int(40 * s), int(h - 170 * s), int(w - 40 * s), int(h - 30 * s)
    d.rounded_rectangle((bx0, by0, bx1, by1), radius=int(22 * s), fill=(10, 16, 26, 205))
    d.text((bx0 + 30 * s, by0 + 18 * s), main, font=font(int(44 * s), True), fill=WHITE + (255,))
    d.text((bx0 + 30 * s, by0 + 80 * s), sub, font=font(int(28 * s)), fill=(170, 182, 200, 255))
    # step counters
    x0, y0, bw, gap = bx1 - int(600 * s), by0 + int(30 * s), int(40 * s), int(8 * s)
    for label, count, col, row in (("up", up, BLUE, 0), ("down", down, GOLD, 1)):
        yy = y0 + row * int(48 * s)
        d.text((x0 - 70 * s, yy - 2 * s), label, font=font(int(26 * s)), fill=(190, 200, 215, 255))
        for k in range(n):
            fill = col + (255,) if k < count else (70, 80, 96, 255)
            d.rectangle((x0 + k * (bw + gap), yy, x0 + k * (bw + gap) + bw, yy + int(34 * s)), fill=fill)
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))


class Scene:
    def __init__(self, model, w, h):
        self.w, self.h = w, h
        self.model, self.data = model, mujoco.MjData(model)
        self.r = mujoco.Renderer(model, h, w)
        self.cam, self.opt = mujoco.MjvCamera(), mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.opt.geomgroup[0] = 1

    def sync(self, q, t):
        self.data.qpos[:] = q
        self.data.time = t
        mujoco.mj_forward(self.model, self.data)

    def render(self, mode, course):
        if mode == "overview":
            xt = course.x_top
            self.cam.lookat[:] = [xt * 0.55, 0.7 if course.layout == "uturn" else 0.0, course.top * 0.4]
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 7.5, 120, -28
        elif mode == "top":       # straight down, whole course in view (x to the right, y up)
            bx = course.boxes()
            xs = [b[0] for b in bx] + [b[1] for b in bx] + [0.0]
            ys = [b[2] for b in bx] + [b[3] for b in bx]
            x0, x1, y0, y1 = min(xs) - 0.35, max(xs) + 0.35, min(ys) - 0.45, max(ys) + 0.45
            tan = 0.4142                                    # tan(fovy/2) for the default 45 degrees
            d = 1.12 * max((y1 - y0) / (2 * tan), (x1 - x0) / (2 * tan * self.w / self.h)) + course.top   # landing is closer to the camera
            self.cam.lookat[:] = [(x0 + x1) / 2, (y0 + y1) / 2, 0.0]
            self.cam.distance, self.cam.azimuth, self.cam.elevation = d, 90, -90
        elif mode == "wide":      # tracks the robot but keeps the stairs in view
            self.cam.lookat[:] = self.data.body("pelvis").xpos
            self.cam.distance, self.cam.azimuth, self.cam.elevation = getattr(self, "wide_dist", 5.6), 125, -22
        else:
            self.cam.lookat[:] = self.data.body("pelvis").xpos
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.8, 128, -16
        self.r.update_scene(self.data, self.cam, self.opt)
        return self.r.render()


# ---------------------------------------------------------------------------------------------- panels
class Strip:
    """Pelvis height and heading against time, with a moving cursor and the route phase shaded."""

    def __init__(self, rec, dt):
        q = rec["q"]
        self.t = np.arange(len(q)) * dt
        z = q[:, 2]
        w, x, y, zz = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
        yaw = np.degrees(np.unwrap(np.arctan2(2 * (w * zz + x * y), 1 - 2 * (y * y + zz * zz))))
        yaw = yaw - yaw[0]
        self.fig = plt.figure(figsize=(19.2, 3.6), dpi=100, facecolor="#0f1722")
        ax = self.fig.add_axes([0.05, 0.2, 0.9, 0.66], facecolor="#162233")
        for spine in ax.spines.values():
            spine.set_color("#3a4a60")
        ax.tick_params(colors="#b8c4d6", labelsize=11)
        lab = rec["label"]
        names = {APPROACH: "approach", CLIMB: "climb", LANDING: "landing + U-turn", DESCEND: "descend", FINISH: "finish"}
        start = 0
        for i in range(1, len(lab) + 1):
            if i == len(lab) or lab[i] != lab[start]:
                ax.axvspan(self.t[start], self.t[min(i, len(lab) - 1)], color=PHASE_COL[lab[start]], alpha=0.20, lw=0)
                if self.t[min(i, len(lab) - 1)] - self.t[start] > 1.5:
                    ax.text((self.t[start] + self.t[min(i, len(lab) - 1)]) / 2, 1.0, names[lab[start]], color="#d8e0ec",
                            ha="center", va="bottom", fontsize=12, transform=ax.get_xaxis_transform())
                start = i
        ax.plot(self.t, z, color="#5eb0ff", lw=2.6, label="pelvis height [m]")
        ax.set_ylabel("height [m]", color="#5eb0ff", fontsize=13)
        ax.set_xlabel("time [s]", color="#b8c4d6", fontsize=12)
        ax2 = ax.twinx()
        ax2.plot(self.t, yaw, color="#f09646", lw=2.6, label="heading change [deg]")
        ax2.set_ylabel("heading change [deg]", color="#f09646", fontsize=13)
        ax2.tick_params(colors="#b8c4d6", labelsize=11)
        for spine in ax2.spines.values():
            spine.set_color("#3a4a60")
        ax.set_xlim(0, self.t[-1])
        self.cursor = ax.axvline(0, color="white", lw=2)
        self.fig.canvas.draw()

    def frame(self, i):
        self.cursor.set_xdata([self.t[min(i, len(self.t) - 1)]] * 2)
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def skeleton_array(skel):
    skel.fig.canvas.draw()
    return np.asarray(skel.fig.canvas.buffer_rgba())[..., :3].copy()


# ---------------------------------------------------------------------------------------------- cards
def title_card(bg_scene):
    bg = Image.fromarray((bg_scene.astype(np.float32) * 0.35).astype(np.uint8))
    img, d = card(bg=bg)
    d.text((110, 330), "A humanoid robot learns to", font=font(76, True), fill=WHITE)
    d.text((110, 425), "climb stairs, turn around and walk down", font=font(76, True), fill=WHITE)
    d.rectangle((110, 540, 420, 548), fill=GOLD)
    d.text((110, 575), "Unitree G1 · reinforcement learning with FastTD3 · MuJoCo simulation", font=font(36), fill=(215, 225, 240))
    d.text((110, 640), "10 steps up  →  180° U-turn  →  10 steps down  →  stand", font=font(36, True), fill=GOLD)
    d.text((110, 980), "Simulation only · no real robot", font=font(28), fill=GREY)
    return img


def task_card(rec, course, dt):
    img, d = card("The task", "One continuous run, no resets, no falling")
    fig = plt.figure(figsize=(10.2, 7.2), dpi=100, facecolor="#0f1722")
    cmap = plt.get_cmap("Greys")
    a1 = fig.add_axes([0.07, 0.56, 0.9, 0.4], facecolor="#162233")
    a2 = fig.add_axes([0.07, 0.08, 0.9, 0.38], facecolor="#162233")
    for (x0, x1, y0, y1, top) in course.boxes():
        c = cmap(0.35 + 0.45 * top / course.top)
        a1.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=c, ec="#222", lw=0.5))
        a2.add_patch(Rectangle((x0, 0), x1 - x0, top, fc=c, ec="#222", lw=0.5, alpha=0.7))
    q, lab = rec["q"], rec["label"]
    for a, ycol in ((a1, 1), (a2, 2)):
        for ph in (APPROACH, CLIMB, LANDING, DESCEND, FINISH):
            m = lab == ph
            idx = np.nonzero(m)[0]
            if len(idx):
                a.plot(q[idx, 0], q[idx, ycol], color=PHASE_COL[ph], lw=3.2, solid_capstyle="round")
        a.tick_params(colors="#b8c4d6", labelsize=13)
        for sp in a.spines.values():
            sp.set_color("#3a4a60")
    a1.set_xlim(-0.2, course.x_landing_end + 0.8), a1.set_ylim(-1.0, course.lane_separation + 1.0)
    a1.set_aspect("equal")
    a1.set_title("Top view (blue climb, orange landing + U-turn, green descend)", color="#d8e0ec", fontsize=11, loc="left")
    a2.set_xlim(-0.2, course.x_landing_end + 0.8), a2.set_ylim(0, course.top + 1.1)
    a2.set_aspect("equal")
    a2.set_title("Side view: pelvis height along the route", color="#d8e0ec", fontsize=12, loc="left")
    img.paste(Image.fromarray(mpl_array(fig)), (90, 230))
    items = ["Climb 10 steps (12 cm high, 30 cm deep)",
             "Stabilise on the landing",
             "Turn 180° on the landing and line up with the second flight",
             "Walk down a parallel flight of 10 steps",
             "Finish standing, without falling"]
    d.text((1200, 250), "What the robot must do", font=font(40, True), fill=GOLD)
    y = bullets(d, 1200, 330, items, 36, 640, gap=26)
    paragraph(d, 1200, y + 20, "The route planner only sends a forward speed and a turn rate. "
              "Every joint movement, including the turn, is produced by the learned policy.", 30, 640, fill=GREY)
    return img


def method_card():
    img, d = card("How it learns", "Reinforcement learning in simulation, on a laptop CPU")
    cols = [("FastTD3", BLUE, [
                "Off-policy actor-critic (TD3 family) with a distributional critic",
                "256 simulated robots in parallel, one shared replay buffer",
                "Official FastTD3 update rules, checked to match the reference code exactly",
                "Only FastTD3 is used: no PPO, no SAC"]),
            ("Robot and senses", GREEN, [
                "Unitree G1, 15 controlled joints: legs and waist",
                "Policy sets joint targets at 50 Hz; arms are held by PD control",
                "Policy sees noisy gyro, gravity direction, joint states, last 3 frames and a 27-point terrain scan",
                "Critic also sees simulator truth (training only)"]),
            ("Curriculum", GOLD, [
                "23 levels, easy to hard: stand → walk → turn → 3, 6, 9, 12 cm step → 3, 6, 10 steps → down → round trip → U-turn",
                "Move up only after ≥ 80% success on noise-free test episodes",
                "Success is checked, not reward: a high reward alone is not accepted"])]
    x = 90
    for title, col, items in cols:
        d.rounded_rectangle((x, 230, x + 570, 960), radius=24, fill=(24, 36, 54))
        d.rectangle((x, 230, x + 570, 240), fill=col)
        d.text((x + 30, 262), title, font=font(44, True), fill=col)
        bullets(d, x + 30, 340, items, 32, 510, gap=26, colour=col)
        x += 610
    return img


def lessons_card():
    img, d = card("What went wrong first", "The first attempts failed; each fix was tested")
    rows = [("First run (2 h)", RED, "Learned to stand, walk and climb a 4 cm step. It could not turn, and at the 12 cm step it learned to wait "
             "instead of climbing. Full task: 0%."),
            ("Fix 1", BLUE, "Turning is rewarded on a one-gait-cycle average (the instant turn rate swings with every step). "
             "Separate turning level and finer 3 cm step increments: 23 levels."),
            ("Fix 2", BLUE, "A penalty for not moving forward, only on stairs."),
            ("My mistake", RED, "The first version of that penalty also applied on flat ground: a robot that could not yet walk lost reward every "
             "step, so falling early paid. Seen as 100% falls after 35 min, stopped, fixed, tested."),
            ("Result", GREEN, "Second run: all 23 levels passed in 4.7 hours of training.")]
    y = 230
    for head, col, body in rows:
        d.rounded_rectangle((90, y, 1830, y + 138), radius=18, fill=(24, 36, 54))
        d.rectangle((90, y, 100, y + 138), fill=col)
        d.text((130, y + 18), head, font=font(36, True), fill=col)
        paragraph(d, 500, y + 18, body, 29, 1290)
        y += 160
    return img


def training_card(plot_path, stats):
    img, d = card("Training", "One run, one random seed")
    plot = Image.open(plot_path).convert("RGB")
    h = 740
    plot = plot.resize((int(plot.width * h / plot.height), h), Image.LANCZOS)
    img.paste(plot, (60, 215))
    x = 60 + plot.width + 40
    y = 240
    for big, small in stats:
        d.text((x, y), big, font=font(52, True), fill=GOLD)
        y = paragraph(d, x, y + 66, small, 26, W - x - 50, fill=GREY) + 34
    d.text((60, 975), "Dotted lines: curriculum promotions. The dip near 14M steps is a PC crash and restart from the saved checkpoint.",
           font=font(24), fill=GREY)
    return img


def results_card(eval_json):
    res = json.load(open(eval_json))["results"]
    levels = ["stand", "walk_fwd", "turn_flat", "walk_flat", "up1_h06", "up1_h12", "up3_h12", "up10", "down10",
              "straight_roundtrip10", "uturn_low", "uturn10_final"]
    nice = {"stand": "stand", "walk_fwd": "walk straight", "turn_flat": "turn on flat", "walk_flat": "walk + turn",
            "up1_h06": "1 step, 6 cm", "up1_h12": "1 step, 12 cm", "up3_h12": "3 steps up", "up10": "10 steps up",
            "down10": "10 steps down", "straight_roundtrip10": "10 up + 10 down", "uturn_low": "U-turn, 1 step",
            "uturn10_final": "FULL TASK"}
    conds = [("nominal", "#5eb0ff", "normal physics"), ("randomized", "#f09646", "randomised physics"),
             ("rev_1_0", "#4cc38a", "other G1 model variant")]
    fig = plt.figure(figsize=(11.4, 8.0), dpi=100, facecolor="#0f1722")
    ax = fig.add_axes([0.25, 0.09, 0.72, 0.80], facecolor="#162233")
    y = np.arange(len(levels))[::-1]
    for k, (c, col, lab) in enumerate(conds):
        vals = [100 * res[l][c]["success_rate"] for l in levels]
        ax.barh(y + (k - 1) * 0.26, vals, height=0.24, color=col, label=lab)
    ax.set_yticks(y, [nice[l] for l in levels], color="#e6ecf5", fontsize=13)
    ax.get_yticklabels()[-1].set_color("#ffcd3c")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_fontsize(15)
    ax.set_xlim(0, 108), ax.set_xlabel("success rate [%]  (20 noise-free episodes each)", color="#b8c4d6", fontsize=13)
    ax.tick_params(axis="x", colors="#b8c4d6", labelsize=12)
    for sp in ax.spines.values():
        sp.set_color("#3a4a60")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, labelcolor="#e6ecf5", fontsize=13)
    img, d = card("Results", "Final policy, evaluated with no exploration noise")
    img.paste(Image.fromarray(mpl_array(fig)), (60, 215))
    f = res["uturn10_final"]
    x = 1260
    d.text((x, 250), "Full task", font=font(40, True), fill=GOLD)
    for k, (c, col, lab) in enumerate([("nominal", BLUE, "normal"), ("randomized", ORANGE, "randomised"), ("rev_1_0", GREEN, "other variant")]):
        xx = x + k * 225
        d.text((xx, 305), f"{f[c]['success_rate']:.0%}", font=font(58, True), fill=col)
        d.text((xx, 390), lab, font=font(24), fill=GREY)
    items = ["Independent check from raw simulator state: 20 of 20 runs reached the top, turned about 180° on the landing "
             "and came back down to the start height",
             "Earlier levels still work, so nothing was forgotten",
             "Turn commands are followed: a +0.6 rad/s command gives +0.61, and −0.6 gives −0.44"]
    bullets(d, x, 480, items, 28, 580, gap=20, colour=GOLD)
    return img


def limits_card():
    img, d = card("Honest limits", "What this result does and does not show")
    items = ["Simulation only. Nothing was tested on a real robot, and this policy must not be run on one",
             "One training run with one random seed; 20 episodes per test cell, so each percentage is a rough estimate",
             "Tested with the training's own randomisation ranges; harder disturbances were not tested",
             "Motor torque limits are an assumption; terrain and position come from the simulator, not from real sensors",
             "Step size tested for the full task: 12 cm high, 30 cm deep",
             "Not done: GPU training and GPU physics",
             "Next: harder tests, more seeds, a perception model, then hardware checks"]
    bullets(d, 90, 235, items, 38, 1740, gap=30, colour=ORANGE)
    return img


def end_card(bg_scene):
    bg = Image.fromarray((bg_scene.astype(np.float32) * 0.30).astype(np.uint8))
    img, d = card(bg=bg)
    d.text((110, 380), "Unitree G1 · FastTD3 · MuJoCo", font=font(80, True), fill=WHITE)
    d.rectangle((110, 495, 420, 503), fill=GOLD)
    d.text((110, 540), "10 steps up, a learned 180° U-turn, 10 steps down.", font=font(40), fill=(215, 225, 240))
    d.text((110, 610), "Code, plots, evaluation tables and report are in the project folder (docs/results.md).", font=font(32), fill=GREY)
    return img


def thumbnail(frame, path):
    img = Image.fromarray(frame).resize((1280, 720), Image.LANCZOS).convert("RGBA")
    shade = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ds = ImageDraw.Draw(shade)
    ds.rectangle((0, 0, 1280, 250), fill=(8, 14, 24, 190))
    img = Image.alpha_composite(img, shade)
    d = ImageDraw.Draw(img)
    d.text((40, 30), "Humanoid robot learns stairs", font=font(66, True), fill=(255, 255, 255))
    d.text((40, 120), "10 up · U-turn · 10 down · FastTD3", font=font(52, True), fill=(255, 205, 60))
    d.text((40, 190), "MuJoCo simulation", font=font(30), fill=(200, 210, 225))
    img.convert("RGB").save(path)


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="demo")
    ap.add_argument("--level", default="uturn10_final")
    ap.add_argument("--quick", action="store_true", help="short layout test")
    a = ap.parse_args()
    torch.set_num_threads(2)
    out_dir = Path(a.out)
    out_dir.mkdir(exist_ok=True)
    run = Path(a.run)
    summary = json.load(open(run / "summary.json"))

    print("recording the episode with the saved policy ...", flush=True)
    rec, ep, course, sim_cfg, dt = record_episode(a.checkpoint, a.level)
    assert ep is not None and ep["success"] and not ep["fell"], "the demo episode must be a success"
    n_steps = course.num_steps
    print(f"episode: success after {ep['time_s']:.1f} s, steps up {ep['steps_up']} down {ep['steps_down']}", flush=True)
    model = build_model(course, "mode_15", sim_cfg, visual=True)
    big, mid = Scene(model, W, H), Scene(model, 1280, 720)
    total = len(rec["q"])
    frames = list(range(0, total, 2))        # 50 Hz control -> 25 fps
    if a.quick:
        frames = frames[: 4 * FPS]
    hold = (lambda s: 1.2) if a.quick else (lambda s: s)

    # backgrounds for the title and end cards
    big.sync(rec["q"][0], 0.0)
    first = big.render("overview", course)
    big.sync(rec["q"][total // 2], 0.0)
    mid_frame = big.render("overview", course)

    path = out_dir / ("g1_stairs_demo_quick.mp4" if a.quick else "g1_stairs_demo.mp4")
    clip = out_dir / ("g1_stairs_full_course_quick.mp4" if a.quick else "g1_stairs_full_course_1080p.mp4")
    out, out_clip = Out(path), Out(clip)

    out.hold(title_card(first), hold(5))
    out.hold(task_card(rec, course, dt), hold(12))
    out.hold(method_card(), hold(15))
    out.hold(lessons_card(), hold(15))
    stats = [(f"{summary['env_steps'] / 1e6:.1f} M", "simulation steps (about 4.7 hours on a laptop CPU)"),
             ("23 of 23", "curriculum levels passed"),
             ("1 seed", "single training run"),
             ("ε-noise", "exploration noise is used only while training; every test is noise-free")]
    stats[3] = ("noise-free", "tests use the deterministic policy; exploration noise is only for learning")
    out.hold(training_card(run / "plots" / "1_learning_overview.png", stats), hold(15))

    print("rendering clip A (overview, 1080p) ...", flush=True)
    n = len(frames)
    for j, i in enumerate(frames):
        big.sync(rec["q"][i], rec["t"][i])
        f = draw_caption(big.render("overview", course), *phase_text(rec, i, n_steps), rec["up"][i], rec["down"][i], n_steps)
        out.put(f, fade_at(j, n))
        out_clip.put(f, fade_at(j, n, 0.2))
        if j == int(n * 0.38):
            thumbnail(f, out_dir / "thumbnail.png")
    out_clip.close()

    print("rendering clip B (follow camera + skeleton + signals) ...", flush=True)
    skel = SkeletonPlot(model, course, trail_seconds=60, dt=dt, layout="column", dark=True)
    strip = Strip(rec, dt)
    for j, i in enumerate(frames):
        mid.sync(rec["q"][i], rec["t"][i])
        scene = draw_caption(mid.render("follow", course), *phase_text(rec, i, n_steps), rec["up"][i], rec["down"][i], n_steps)
        skel.update(mid.data, f"step {rec['up'][i]} up / {rec['down'][i]} down")
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:] = BG
        canvas[0:720, 0:1280] = scene
        canvas[0:720, 1280:1920] = skeleton_array(skel)
        canvas[720:1080, 0:1920] = strip.frame(i)
        out.put(canvas, fade_at(j, n))

    out.hold(results_card(run / "eval_final" / "evaluation.json"), hold(16))
    out.hold(limits_card(), hold(13))
    out.hold(end_card(mid_frame), hold(6))
    out.close()
    print(f"wrote {path} ({out.n / FPS:.0f} s) and {clip}", flush=True)


if __name__ == "__main__":
    main()
