"""Evaluate a checkpoint WITHOUT exploration noise, in a separate environment.

  python evaluation/evaluate.py checkpoints/run1/latest.pt --episodes 20

Conditions:
  nominal     nominal physics, no sensor noise or pushes; only the start pose varies
  randomized  held-out domain randomisation (different seed from training), noise, pushes
  rev_1_0     nominal, on the robustness robot variant
The final task is level 'uturn10_final': success means 10 steps up, the turn,
10 steps down, and standing at the bottom for 2 s, without falling.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.fast_td3.agent import DeterministicPolicy  # noqa: E402
from environments.g1_stairs_env import G1StairsEnv  # noqa: E402
from evaluation.metrics import summarise  # noqa: E402
from training.curriculum import build_levels  # noqa: E402

DEFAULT_LEVELS = ["stand", "walk_fwd", "turn_flat", "walk_flat", "up1_h06", "up1_h12", "up10", "down10",
                  "straight_roundtrip10",
                  "uturn10_final"]
CONDITIONS = ["nominal", "randomized", "rev_1_0"]


def run_episodes(policy, env_cfg, levels, level_index, episodes, condition, seed):
    """First episode of each of `episodes` parallel environments."""
    env = G1StairsEnv(levels, episodes, cfg=env_cfg, seed=seed, fixed_level=level_index,
                      randomize=condition == "randomized", allow_mid_spawn=False,
                      variant="rev_1_0" if condition == "rev_1_0" else "mode_15",
                      init_jitter=True)
    obs, _ = env.reset()
    records = {}
    while len(records) < episodes:
        obs, _, _, info = env.step(policy(obs))
        for ep in info["episodes"]:
            records.setdefault(ep["env"], ep)
    env.close()
    return [records[i] for i in range(episodes)]


def evaluate(checkpoint, level_names, conditions, episodes, seed=10_000, out_dir=None):
    torch.set_num_threads(2)
    policy = DeterministicPolicy(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    env_cfg = state["env_cfg"]
    levels = build_levels(env_cfg["stairs"])
    names = [lv.name for lv in levels]
    results = {"checkpoint": str(checkpoint), "iteration": policy.info["iteration"],
               "env_steps": policy.info["env_steps"], "train_minutes": policy.info["train_seconds"] / 60,
               "training_level_reached": names[policy.info["curriculum"]["level"]],
               "episodes_per_cell": episodes, "seed": seed, "results": {}}
    for name in level_names:
        idx = names.index(name)
        results["results"][name] = {}
        for cond in conditions:
            eps = run_episodes(policy, env_cfg, levels, idx, episodes, cond, seed)
            s = summarise(eps, levels[idx].course.task, levels[idx].course.layout)
            results["results"][name][cond] = s
            extra = ""
            if "mean_steps_up" in s:
                extra += f" | steps up {s['mean_steps_up']:.1f}/{s['num_steps']}"
            if "mean_steps_down" in s:
                extra += f" | down {s['mean_steps_down']:.1f}/{s['num_steps']}"
            print(f"{name:22} {cond:10} success {s['success_rate']:5.0%} | falls {s['falls']:3d}/{episodes} | "
                  f"time {s['mean_episode_time_s']:5.1f}s | tilt {s['torso_tilt_mean_deg']:5.1f} deg | "
                  f"reward {s['mean_reward']:6.2f}{extra}", flush=True)
    out_dir = Path(out_dir or ROOT / "logs" / Path(checkpoint).parent.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation.json").write_text(json.dumps(results, indent=2))
    (out_dir / "evaluation.md").write_text(to_markdown(results))
    return results


def to_markdown(r):
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    num = lambda x, f="{:.1f}": "-" if x is None else f.format(x)
    lines = ["# Evaluation (no exploration noise)", "",
             f"Checkpoint `{r['checkpoint']}`: {r['env_steps']:,} env steps, {r['train_minutes']:.0f} min; "
             f"training curriculum was at `{r['training_level_reached']}`. {r['episodes_per_cell']} episodes per row.", "",
             "| Level | Condition | Success (95% CI) | Falls | Timeouts | Climb all | Steps up | Descend all | Steps down "
             "| Reward | Finish time s | Tilt mean/max deg | Roll-pitch rate | Slip m/s | Action change | Power W |",
             "|---" * 16 + "|"]
    for level, by in r["results"].items():
        for cond, s in by.items():
            lines.append(
                f"| {level} | {cond} | {pct(s['success_rate'])} ({pct(s['success_ci95'][0])}-{pct(s['success_ci95'][1])}) "
                f"| {s['falls']} | {s['timeouts']} | {pct(s.get('climb_success_rate'))} | {num(s.get('mean_steps_up'))} "
                f"| {pct(s.get('descend_success_rate'))} | {num(s.get('mean_steps_down'))} | {s['mean_reward']:.2f} "
                f"| {num(s['mean_completion_time_s'])} | {s['torso_tilt_mean_deg']:.1f} / {s['torso_tilt_max_deg']:.1f} "
                f"| {s['base_roll_pitch_rate_rad_s']:.2f} | {s['foot_slip_m_s']:.3f} | {s['action_change_per_step']:.3f} "
                f"| {s['mean_power_W']:.0f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--levels", nargs="*", default=DEFAULT_LEVELS)
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--out-dir")
    a = ap.parse_args(argv)
    evaluate(a.checkpoint, a.levels, a.conditions, a.episodes, a.seed, a.out_dir)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
