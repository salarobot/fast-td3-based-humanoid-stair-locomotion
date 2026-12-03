"""Live skeleton plot of the robot: 3D view, side view (x-z) with the stair profile, top view (x-y) with the path.

Bones join each body to its parent (positions are the joint locations of the MuJoCo model); red dots mark feet
in contact with the terrain. Used by visualize.py with --skeleton (live window) or --skeleton-png (image).
"""
from collections import deque

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

PAPER_COLOR = {    # colour, line style, marker, marker face: left solid / right dashed
    "left leg": ("#2a6fdb", "-", "o", "#2a6fdb"), "right leg": ("#d9730d", "--", "s", "white"),
    "left arm": ("#79b6ec", "-", "o", "#79b6ec"), "right arm": ("#f0a35e", "--", "s", "white"),
    "trunk": ("#222222", "-", "o", "#222222"),
}
PAPER = {          # black and white: legs black, arms gray
    "left leg": ("black", "-", "o", "black"), "right leg": ("black", "--", "s", "white"),
    "left arm": ("#707070", "-", "o", "#707070"), "right arm": ("#707070", "--", "s", "white"),
    "trunk": ("black", "-", "o", "black"),
}
GROUPS = {          # name: (colour, predicate on body name)
    "left leg": ("#2a6fdb", lambda n: n.startswith("left_") and any(k in n for k in ("hip", "knee", "ankle"))),
    "right leg": ("#d9730d", lambda n: n.startswith("right_") and any(k in n for k in ("hip", "knee", "ankle"))),
    "left arm": ("#4aa3df", lambda n: n.startswith("left_") and any(k in n for k in ("shoulder", "elbow", "wrist"))),
    "right arm": ("#f0a35e", lambda n: n.startswith("right_") and any(k in n for k in ("shoulder", "elbow", "wrist"))),
    "trunk": ("#444444", lambda n: n in ("pelvis", "waist_yaw_link", "waist_roll_link", "torso_link")),
}


class SkeletonPlot:
    def __init__(self, model, course, trail_seconds=12.0, dt=0.02, title="G1 skeleton", follow=True, layout="row3", dark=False, paper=False,
                 figsize=None, bw=False):
        self.model, self.course, self.follow, self.dark, self.paper, self.bw = model, course, follow, dark, paper, bw
        if paper:      # academic look: serif font (Times New Roman metrics), black on white
            plt.rcParams.update({"font.family": "serif", "axes.unicode_minus": False, "mathtext.fontset": "stix",
                                 "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "FreeSerif"]})
        self.names = [model.body(i).name for i in range(model.nbody)]
        robot = [i for i, n in enumerate(self.names) if n not in ("world", "terrain", "scenery")]
        self.bones = {g: [(int(model.body_parentid[i]), i) for i in robot
                          if pred(self.names[i]) and self.names[int(model.body_parentid[i])] not in ("world",)]
                      for g, (_, pred) in GROUPS.items()}
        # a leg's first bone starts at the pelvis; waist/arms hang from the trunk
        self.feet = [i for i, n in enumerate(self.names) if n.endswith("ankle_roll_link")]
        self.trail = deque(maxlen=int(trail_seconds / dt))
        self.column = layout in ("column", "column3")
        if layout == "column3":   # 640x1080 panel: 3D view, side view, top view stacked
            self.fig = plt.figure(figsize=figsize or (6.4, 10.8), dpi=100)
            gs = self.fig.add_gridspec(3, 1, height_ratios=[1.15, 1.1, 0.95])
            self.a3 = self.fig.add_subplot(gs[0], projection="3d", **({"computed_zorder": False} if paper else {}))
            self.a2, self.a1 = self.fig.add_subplot(gs[1]), self.fig.add_subplot(gs[2])
        elif self.column:    # compact 640x720 panel: side view above top view (no 3D)
            self.fig = plt.figure(figsize=(6.4, 7.2), dpi=100)
            gs = self.fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0])
            self.a2, self.a1, self.a3 = self.fig.add_subplot(gs[0]), self.fig.add_subplot(gs[1]), None
        else:
            self.fig = plt.figure(figsize=(17, 6.2))
            if hasattr(self.fig.canvas, "manager") and self.fig.canvas.manager:
                self.fig.canvas.manager.set_window_title(title)
            gs = self.fig.add_gridspec(1, 3, width_ratios=[1.2, 1.2, 1.1])
            self.a3 = self.fig.add_subplot(gs[0], projection="3d")
            self.a2 = self.fig.add_subplot(gs[1])
            self.a1 = self.fig.add_subplot(gs[2])
        self._static()
        self.lines3, self.lines2, self.lines1 = {}, {}, {}
        for g, (col, _) in GROUPS.items():
            if paper:
                col, ls, mk, mfc = (PAPER if bw else PAPER_COLOR)[g]
                fmt = dict(color=col, ls=ls, marker=mk, mfc=mfc, mec=col)
            else:
                fmt = dict(color=col, ls="-", marker="o")
            if self.a3 is not None:
                self.lines3[g] = self.a3.plot([], [], [], lw=3.0 if paper else 3.6, ms=5 if paper else 5, zorder=5, **fmt)[0]
            self.lines2[g] = self.a2.plot([], [], lw=2.4 if paper else 3.2, ms=4.5 if paper else 5, **fmt)[0]
            self.lines1[g] = self.a1.plot([], [], "-", color=fmt["color"], lw=1.8)[0]
        foot_c, foot_mec = ("black", "black") if (paper and bw) else ("#d62728", "k")      # contact feet are red
        trail_c = "#555555" if (paper and bw) else "#2e8b57"
        self.foot3 = self.a3.plot([], [], [], "o", color=foot_c, ms=8 if paper else 9, mec=foot_mec, zorder=6)[0] if self.a3 is not None else None
        self.foot2 = self.a2.plot([], [], "o", color=foot_c, ms=8 if paper else 9, mec=foot_mec, label="foot in contact")[0]
        self.trail2 = self.a2.plot([], [], ":", color=trail_c, lw=1.4 if paper else 1.2, label="pelvis path")[0]
        self.trail1 = self.a1.plot([], [], "-" if not paper else "--", color=trail_c, lw=1.5, label="pelvis path")[0]
        self.a2.legend(loc="upper left", fontsize=8, frameon=False)
        self.text = self.fig.text(0.5, 0.97, "", ha="center", fontsize=9 if self.column else 11)
        self.fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2)
        if self.column:
            self.fig.subplots_adjust(hspace=0.5)
        if self.column and self.a3 is not None and not paper:      # let the 3D view use the full panel width
            self.a3.set_position([-0.03, 0.635, 1.03, 0.29])
        if paper and self.a3 is not None:
            self.fig.subplots_adjust(top=0.975, bottom=0.08, left=0.17, right=0.95, hspace=0.40)
            self.a3.set_position([0.04, 0.715, 0.86, 0.265])
        if dark:
            self._dark()
        if paper:
            self._paper()

    def _paper(self):
        """Black-and-white academic style: white background, black axes, serif text, no info line."""
        self.fig.patch.set_facecolor("white")
        self.text.set_visible(False)
        for a, tag in ((self.a3, "(a)"), (self.a2, "(b)"), (self.a1, "(c)")):
            if a is None:
                continue
            a.set_facecolor("white")
            a.set_title("", loc="center")                       # drop the descriptive title: only (a), (b), (c)
            a.set_title(tag, fontsize=16, loc="left", color="black")
            a.xaxis.label.set_color("black"), a.yaxis.label.set_color("black")
            a.xaxis.label.set_fontsize(14), a.yaxis.label.set_fontsize(14)
            a.tick_params(colors="black", labelsize=12)
        for a in (self.a2, self.a1):
            a.grid(alpha=0.45, color="#bbbbbb", lw=0.6, ls="--")
            for sp in a.spines.values():
                sp.set_color("black"), sp.set_linewidth(1.0)
        if self.a3 is not None:
            self.a3.zaxis.label.set_color("black"), self.a3.zaxis.label.set_fontsize(13)
            self.a3.tick_params(labelsize=9)
            for axis in (self.a3.xaxis, self.a3.yaxis, self.a3.zaxis):
                axis.set_pane_color((1, 1, 1, 0.0))
                axis._axinfo["grid"]["color"] = (0.7, 0.7, 0.7, 0.7)
        leg = self.a2.get_legend()
        if leg:
            leg.set_frame_on(True)
            leg.get_frame().set_edgecolor("black"), leg.get_frame().set_facecolor("white"), leg.get_frame().set_linewidth(0.8)
            for t in leg.get_texts():
                t.set_fontsize(11), t.set_color("black")

    def _dark(self):
        """Dark theme for video: matches the demo cards."""
        bg, panel, fg = "#0f1722", "#162233", "#d8e0ec"
        self.fig.patch.set_facecolor(bg)
        for a in (self.a2, self.a1):
            a.set_facecolor(panel)
            a.title.set_color(fg), a.xaxis.label.set_color(fg), a.yaxis.label.set_color(fg)
            a.tick_params(colors=fg)
            a.grid(alpha=0.18, color="#8aa0bf")
            for sp in a.spines.values():
                sp.set_color("#3a4a60")
        leg = self.a2.get_legend()
        if leg:
            for t in leg.get_texts():
                t.set_color(fg)
        self.text.set_color(fg)
        self.lines2["trunk"].set_color("#e6e6e6"), self.lines1["trunk"].set_color("#e6e6e6")
        if self.a3 is not None:
            self.lines3["trunk"].set_color("#e6e6e6")
            self.a3.set_facecolor(bg)
            self.a3.title.set_color(fg)
            for axis in (self.a3.xaxis, self.a3.yaxis, self.a3.zaxis):
                axis.set_pane_color((0.09, 0.14, 0.2, 1.0))
                axis.label.set_color(fg)
                axis._axinfo["grid"]["color"] = (0.55, 0.63, 0.75, 0.25)
            self.a3.tick_params(colors=fg, labelsize=7)

    def _static(self):
        c = self.course
        boxes = [b for b in c.boxes()] or []
        xs = [b[0] for b in boxes] + [b[1] for b in boxes] or [0, 4]
        ys = [b[2] for b in boxes] + [b[3] for b in boxes] or [-1, 1]
        x0, x1, y0, y1 = min(xs) - 1.0, max(xs) + 1.0, min(ys) - 0.8, max(ys) + 0.8
        zt = max(c.top, 0.3) + 1.2
        self.lim = (x0, x1, y0, y1, zt)
        cmap = plt.get_cmap("Greys")
        shade = (lambda top: cmap(0.10 + 0.28 * top / max(c.top, 1e-6))) if self.paper else (lambda top: cmap(0.35 + 0.45 * top / max(c.top, 1e-6)))
        edge, a_side, a_top = ("black", 0.95, 0.9) if self.paper else ("#333", 0.5, 0.6)
        faces, colors = [], []
        for (bx0, bx1, by0, by1, top) in boxes:
            col = shade(top)
            faces += [[(bx0, by0, top), (bx1, by0, top), (bx1, by1, top), (bx0, by1, top)],
                      [(bx0, by0, 0), (bx0, by0, top), (bx0, by1, top), (bx0, by1, 0)],
                      [(bx1, by0, 0), (bx1, by0, top), (bx1, by1, top), (bx1, by1, 0)],
                      [(bx0, by0, 0), (bx1, by0, 0), (bx1, by0, top), (bx0, by0, top)],
                      [(bx0, by1, 0), (bx1, by1, 0), (bx1, by1, top), (bx0, by1, top)]]
            colors += [col] * 5
        self.boxes3 = boxes
        if self.paper and self.a3 is not None:
            self.poly3 = Poly3DCollection([], edgecolors="black", linewidths=0.6, zorder=1)
            self.a3.add_collection3d(self.poly3)
        elif faces and self.a3 is not None:
            self.a3.add_collection3d(Poly3DCollection(faces, facecolors=colors, edgecolors="black" if self.paper else "#333", linewidths=0.4, alpha=0.55 if self.paper else 0.30))
        if self.a3 is not None:
            self.a3.set_xlim(x0, x1), self.a3.set_ylim(y0, y1), self.a3.set_zlim(0, zt)
            if self.paper:      # close-up that follows the robot: x/y window 3.6 m, z 0..2.6 m
                self.win = (2.8, 2.8, 2.4)
                self.a3.set_box_aspect(self.win, zoom=1.2)
            else:
                self.a3.set_box_aspect((x1 - x0, y1 - y0, zt), zoom=1.3 if self.column else 1.0)
            self.a3.view_init(elev=24, azim=-58)
            self.a3.set_title("3D skeleton (whole course)" if not self.paper else "", fontsize=10)
            self.a3.set_xlabel("x [m]"), self.a3.set_ylabel("y [m]"), self.a3.set_zlabel("z [m]")
        # side view: stairs as rectangles (both lanes overlap in projection)
        for (bx0, bx1, by0, by1, top) in boxes:
            self.a2.add_patch(Rectangle((bx0, 0), bx1 - bx0, top, fc=shade(top),
                                        ec=edge, lw=0.6, alpha=a_side))
        self.a2.axhline(0, color="black" if self.paper else "#555", lw=1)
        self.a2.set_xlim(x0, x1), self.a2.set_ylim(-0.1, zt)
        self.a2.set_aspect("equal")
        self.a2.set_title("Side view (x-z), follows the robot" if self.follow else "Side view (x-z)", fontsize=10)
        self.a2.set_xlabel("x [m]"), self.a2.set_ylabel("height z [m]")
        # top view
        for (bx0, bx1, by0, by1, top) in boxes:
            self.a1.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0,
                                        fc=shade(top), ec=edge, lw=0.6, alpha=a_top))
        self.a1.set_xlim(x0, x1), self.a1.set_ylim(y0, y1)
        self.a1.set_aspect("equal")
        self.a1.set_title("Top view (x-y)", fontsize=10)
        self.a1.set_xlabel("x [m]"), self.a1.set_ylabel("y [m]")
        for a in (self.a2, self.a1):
            a.grid(alpha=0.25)

    def clear_trail(self):
        self.trail.clear()

    def update(self, data, info=""):
        x = data.xpos
        for g, bones in self.bones.items():
            pts = np.full((len(bones) * 3, 3), np.nan)
            for k, (p, c) in enumerate(bones):
                pts[3 * k], pts[3 * k + 1] = x[p], x[c]
            if self.a3 is not None:
                self.lines3[g].set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
            self.lines2[g].set_data(pts[:, 0], pts[:, 2])
            self.lines1[g].set_data(pts[:, 0], pts[:, 1])
        touching = set()
        feet_bodies = {self.model.body(b).id for b in self.feet}
        for k in range(data.ncon):
            con = data.contact[k]
            for gid in (con.geom1, con.geom2):
                b = int(self.model.geom_bodyid[gid])
                if b in feet_bodies and self.names[int(self.model.geom_bodyid[con.geom2 if gid == con.geom1 else con.geom1])] == "terrain":
                    touching.add(b)
        fp = np.array([x[b] for b in touching]) if touching else np.zeros((0, 3))
        if self.a3 is not None:
            self.foot3.set_data_3d(fp[:, 0], fp[:, 1], fp[:, 2])
        self.foot2.set_data(fp[:, 0], fp[:, 2])
        pelvis = x[1].copy()
        self.trail.append(pelvis)
        tr = np.array(self.trail)
        self.trail2.set_data(tr[:, 0], tr[:, 2])
        self.trail1.set_data(tr[:, 0], tr[:, 1])
        if self.paper and self.a3 is not None:
            wx, wy, wz = self.win
            px, py = float(pelvis[0]), float(pelvis[1])
            lo_x, hi_x, lo_y, hi_y = px - wx / 2, px + wx / 2, py - wy / 2, py + wy / 2
            self.a3.set_xlim(lo_x, hi_x), self.a3.set_ylim(lo_y, hi_y), self.a3.set_zlim(0, wz)
            faces, cols = [], []
            cmap = plt.get_cmap("Greys")
            for (bx0, bx1, by0, by1, top) in self.boxes3:
                cx0, cx1, cy0, cy1 = max(bx0, lo_x), min(bx1, hi_x), max(by0, lo_y), min(by1, hi_y)
                if cx0 >= cx1 or cy0 >= cy1 or top <= 1e-6:
                    continue
                t = 0.14 + 0.22 * top / max(self.course.top, 1e-6)
                faces += [[(cx0, cy0, top), (cx1, cy0, top), (cx1, cy1, top), (cx0, cy1, top)],
                          [(cx0, cy0, 0), (cx1, cy0, 0), (cx1, cy0, top), (cx0, cy0, top)],
                          [(cx1, cy0, 0), (cx1, cy1, 0), (cx1, cy1, top), (cx1, cy0, top)],
                          [(cx0, cy0, 0), (cx0, cy1, 0), (cx0, cy1, top), (cx0, cy0, top)]]
                cols += [cmap(t * 0.55), cmap(t + 0.12), cmap(t + 0.22), cmap(t + 0.18)]
            self.poly3.set_verts(faces)
            self.poly3.set_facecolor(cols)
        if self.follow:
            px, py, pz = pelvis
            self.a2.set_xlim(px - 1.6, px + 1.6), self.a2.set_ylim(pz - 1.25, pz + 0.95)
        self.text.set_text(f"t = {data.time:5.1f} s    pelvis height {pelvis[2]:.2f} m    {info}")

    def draw(self):
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def save(self, path):
        self.fig.savefig(path, dpi=110)
