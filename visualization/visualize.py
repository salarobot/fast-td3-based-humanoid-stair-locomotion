"""Watch a policy on the course, live or as a video.

  python visualization/visualize.py --checkpoint checkpoints/run1/latest.pt                 # live viewer
  python visualization/visualize.py --checkpoint ... --level walk_flat --video out.mp4      # video file
  python visualization/visualize.py --level uturn10_final --video course.mp4                # no policy: zero actions

Physics runs on the collision model used in training; the meshes are display only.
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint")
    ap.add_argument("--level", default="uturn10_final")
    ap.add_argument("--video", help="write an mp4 instead of opening the viewer")
    ap.add_argument("--snapshot", help="write one PNG of the initial scene")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--variant", default="mode_15", choices=["mode_15", "rev_1_0"])
    ap.add_argument("--overview", action="store_true", help="fixed camera showing the whole course")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skeleton", action="store_true", help="also open a live skeleton plot (3D, side, top view)")
    ap.add_argument("--skeleton-png", help="run the policy for --seconds and save a skeleton plot with the path")
    ap.add_argument("--skeleton-every", type=int, default=3, help="redraw the skeleton every N control steps")
    a = ap.parse_args(argv)
    if a.video or a.snapshot:
        os.environ.setdefault("MUJOCO_GL", "egl")
    import matplotlib

    matplotlib.use("Agg" if a.skeleton_png else "TkAgg")

    import mujoco
    import numpy as np

    from algorithms.fast_td3.agent import DeterministicPolicy
    from environments.g1_stairs_env import G1StairsEnv, load_env_config
    from environments.stairs_environment import build_model
    from training.curriculum import build_levels

    policy = DeterministicPolicy(a.checkpoint) if a.checkpoint else None
    cfg = load_env_config()
    levels = build_levels(cfg["stairs"])
    index = [lv.name for lv in levels].index(a.level)
    env = G1StairsEnv(levels, 1, cfg=cfg, seed=a.seed, fixed_level=index, randomize=False,
                      allow_mid_spawn=False, variant=a.variant, init_jitter=a.seed != 0)
    obs, _ = env.reset()
    course = levels[index].course
    model = build_model(course, a.variant, cfg["sim"], visual=True)
    data = mujoco.MjData(model)

    def sync():
        data.qpos[:] = env.state[0, 1:1 + env.nq]
        data.time = env.state[0, 0]
        mujoco.mj_forward(model, data)

    def step():
        nonlocal obs
        action = policy(obs) if policy else np.zeros((1, env.num_actions))
        obs, _, _, info = env.step(action)
        for ep in info["episodes"]:
            print(f"episode: success={ep['success']} fell={ep['fell']} steps up {ep['steps_up']} "
                  f"down {ep['steps_down']} of {ep['num_steps']} after {ep['time_s']:.1f} s")
        return bool(info["episodes"])

    def camera(cam):
        if a.overview:
            xt = course.x_top if course.layout != "flat" else 2.0
            cam.lookat[:] = [xt * 0.55, 0.7 if course.layout == "uturn" else 0.0, course.top * 0.4]
            cam.distance, cam.azimuth, cam.elevation = 7.5, 120, -28
        else:
            cam.lookat[:] = data.body("pelvis").xpos
            cam.distance, cam.azimuth, cam.elevation = 3.2, 125, -15

    sync()
    skel = None
    if a.skeleton or a.skeleton_png:
        from visualization.skeleton_plot import SkeletonPlot

        skel = SkeletonPlot(model, course, dt=env.dt, title=f"G1 skeleton: {a.level}")
        if a.skeleton:
            import matplotlib.pyplot as plt

            plt.show(block=False)
    if a.skeleton_png:
        for k in range(int(a.seconds / env.dt)):
            ended = step()
            sync()
            skel.update(data)
            if ended:
                break
        skel.save(a.skeleton_png)
        print("wrote", a.skeleton_png)
    elif a.video or a.snapshot:
        renderer = mujoco.Renderer(model, 540, 960)
        cam = mujoco.MjvCamera()
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0  # hide collision shapes of the robot
        opt.geomgroup[0] = 1  # terrain

        def frame():
            camera(cam)
            renderer.update_scene(data, cam, opt)
            return renderer.render()

        import imageio.v2 as imageio

        if a.snapshot:
            imageio.imwrite(a.snapshot, frame())
            print("wrote", a.snapshot)
        if a.video:
            writer = imageio.get_writer(a.video, fps=25, macro_block_size=1)
            for k in range(int(a.seconds / env.dt)):
                if k % 2 == 0:
                    sync()
                    writer.append_data(frame())
                if step():
                    break
            writer.close()
            print("wrote", a.video)
        renderer.close()
    else:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.opt.geomgroup[3] = 0
            count = 0
            while viewer.is_running():
                t0 = time.time()
                ended = step()
                with viewer.lock():
                    sync()
                    camera(viewer.cam)
                viewer.sync()
                if skel is not None:
                    if ended:
                        skel.clear_trail()
                    skel.update(data)
                    count += 1
                    if count % a.skeleton_every == 0:
                        skel.draw()
                time.sleep(max(0.0, env.dt - (time.time() - t0)))
    env.close()


if __name__ == "__main__":
    main()
