"""Video with the environment on the left and three plots stacked on the right (3D skeleton, side view, top view).

  python visualization/make_side_by_side_video.py --checkpoint checkpoints/cpu_v3/latest.pt --out demo/g1_env_and_plots.mp4
  python visualization/make_side_by_side_video.py ... --paper --out demo/g1_paper_style.mp4     # academic look
  python visualization/make_side_by_side_video.py ... --paper --png-at 16 --out frame.png      # one frame to check

--paper: white background, coloured plots (or --bw) in a Times-style serif font, no captions; the only texts are the
headings "Simulation" and "Plots" (and the axis labels of the plots).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from environments.stairs_environment import build_model  # noqa: E402
from visualization.make_demo_video import (BG, FPS, H, Out, Scene, W, draw_caption, fade_at, phase_text,  # noqa: E402
                                           record_episode, skeleton_array)
from visualization.skeleton_plot import SkeletonPlot  # noqa: E402

LEFT = 1280
SERIF = ["/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"]
HEAD = 78            # height of the heading band in paper mode


def heading(canvas, text, x0, x1):
    img = Image.fromarray(canvas)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(SERIF[0], 46)
    w = d.textlength(text, font=f)
    d.text(((x0 + x1) / 2 - w / 2, 12), text, font=f, fill=(0, 0, 0))
    return np.asarray(img)


def frame_border(canvas, x0, y0, x1, y1, t=2):
    canvas[y0:y0 + t, x0:x1] = 0
    canvas[y1 - t:y1, x0:x1] = 0
    canvas[y0:y1, x0:x0 + t] = 0
    canvas[y0:y1, x1 - t:x1] = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="demo/g1_env_and_plots.mp4")
    ap.add_argument("--level", default="uturn10_final")
    ap.add_argument("--paper", action="store_true", help="academic style: white background, serif, no captions; "
                                                       "left column = perspective + top view, right = three coloured plots")
    ap.add_argument("--bw", action="store_true", help="with --paper: plots in black and white only")
    ap.add_argument("--png-at", type=float, help="write one PNG of this time (s) instead of a video")
    a = ap.parse_args()
    torch.set_num_threads(2)
    rec, ep, course, sim_cfg, dt = record_episode(a.checkpoint, a.level)
    assert ep is not None and ep["success"] and not ep["fell"], "the episode must be a success"
    n_steps = course.num_steps
    print(f"episode: success after {ep['time_s']:.1f} s, up {ep['steps_up']} down {ep['steps_down']}", flush=True)
    model = build_model(course, "mode_15", sim_cfg, visual=True, paper=a.paper)
    top = HEAD if a.paper else 0
    MAIN_H = 540                                          # paper mode: perspective view above, top view below
    scene = Scene(model, LEFT, MAIN_H if a.paper else H - top)
    if a.paper:
        scene.wide_dist = 4.5
    scene_top = Scene(model, LEFT, H - top - MAIN_H) if a.paper else None
    if a.paper:
        skel = SkeletonPlot(model, course, trail_seconds=60, dt=dt, layout="column3", paper=True, bw=a.bw,
                            figsize=(6.4, (H - top) / 100))
    else:
        skel = SkeletonPlot(model, course, trail_seconds=60, dt=dt, layout="column3", dark=True)
    frames = list(range(0, len(rec["q"]), 2))
    n = len(frames)

    def compose(i):
        scene.sync(rec["q"][i], rec["t"][i])
        left = scene.render("wide", course)
        if a.paper:
            scene_top.sync(rec["q"][i], rec["t"][i])
            left = np.concatenate([left, scene_top.render("top", course)], axis=0)
        if not a.paper:
            left = draw_caption(left, *phase_text(rec, i, n_steps), rec["up"][i], rec["down"][i], n_steps)
        skel.update(scene.data, f"step {rec['up'][i]} up / {rec['down'][i]} down")
        canvas = np.full((H, W, 3), 255 if a.paper else 0, np.uint8)
        if not a.paper:
            canvas[:] = BG
        canvas[top:, :LEFT] = left
        canvas[top:, LEFT:] = skeleton_array(skel)
        if a.paper:
            frame_border(canvas, 0, top, LEFT, top + MAIN_H)
            frame_border(canvas, 0, top + MAIN_H, LEFT, H)
            frame_border(canvas, LEFT, top, W, H)
            canvas = heading(canvas, "Simulation", 0, LEFT)
            canvas = heading(canvas, "Plots", LEFT, W)
        return canvas

    if a.png_at is not None:
        target = min(int(a.png_at / dt) // 2 * 2, len(rec["q"]) - 1)
        for i in range(0, target, 2):                       # build the path trail without drawing
            scene.sync(rec["q"][i], rec["t"][i])
            skel.update(scene.data)
        Image.fromarray(compose(target)).save(a.out)
        print("wrote", a.out)
        return
    out = Out(Path(a.out))
    for j, i in enumerate(frames):
        out.put(compose(i), 1.0 if a.paper else fade_at(j, n))
    out.close()
    print(f"wrote {a.out} ({out.n / FPS:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
