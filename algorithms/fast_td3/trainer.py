"""Training loop with curriculum, logging, and checkpoints that can resume (correction D3)."""
import csv
import json
import random
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from environments.g1_stairs_env import G1StairsEnv
from training.curriculum import Curriculum, build_levels

from .agent import FastTD3Agent
from .replay_buffer import ReplayBuffer

EPISODE_FIELDS = ["iteration", "env_steps", "env", "level", "level_name", "probe", "mid_spawn", "success",
                  "fell", "return", "length", "time_s", "num_steps", "steps_up", "steps_down", "reached_top",
                  "turned", "mean_tilt_deg", "max_tilt_deg", "base_roll_pitch_rate", "foot_slip_m_s",
                  "action_delta", "energy_J", "lin_vel_error", "yaw_rate_error", "speed_limit_violation_frac"]


class CsvLog:
    def __init__(self, path: Path, fields=None):
        self.path, self.fields = path, fields
        if path.exists():
            with path.open() as f:
                self.fields = next(csv.reader(f))

    def write(self, row: dict):
        new = not self.path.exists()
        if new and self.fields is None:
            self.fields = list(row)
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


class Trainer:
    def __init__(self, cfg: dict, env_cfg: dict, run_name: str, root: Path, resume=None):
        self.cfg, self.env_cfg = cfg, env_cfg
        self.log_dir = root / "logs" / run_name
        self.ckpt_dir = root / "checkpoints" / run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        if not resume and (self.log_dir / "metrics.csv").exists():
            raise SystemExit(f"run '{run_name}' already has logs; use --resume or another --run-name")

        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.set_num_threads(cfg["torch_threads"])
        if cfg["device"] == "cuda" and not torch.cuda.is_available():
            raise SystemExit("profile requires CUDA but torch.cuda.is_available() is False")
        self.device = torch.device(cfg["device"])

        self.levels = build_levels(env_cfg["stairs"])
        self.curriculum = Curriculum(self.levels, **cfg["curriculum"])
        n = cfg["num_envs"]
        self.env = G1StairsEnv(self.levels, n, cfg=env_cfg, curriculum=self.curriculum, seed=cfg["seed"],
                               num_probes=cfg["num_probe_envs"])
        self.agent = FastTD3Agent(self.env.num_obs, self.env.num_privileged_obs, self.env.num_actions, n,
                                  cfg, cfg["device"])
        self.replay = ReplayBuffer(n, cfg["buffer_size"], self.env.num_obs, self.env.num_actions,
                                   self.env.num_privileged_obs, cfg["num_steps"], cfg["gamma"], cfg["device"])
        print(f"obs {self.env.num_obs}, critic obs {self.env.num_privileged_obs}, actions {self.env.num_actions}; "
              f"replay {self.replay.nbytes() / 2**30:.2f} GiB for {n * cfg['buffer_size']:,} transitions", flush=True)

        self.iteration, self.env_steps, self.train_seconds = 0, 0, 0.0
        if resume:
            self.load(Path(resume))
        (self.log_dir / "config.json").write_text(json.dumps({"train": cfg, "env": env_cfg}, indent=2))
        self.metrics_log = CsvLog(self.log_dir / "metrics.csv")
        self.episode_log = CsvLog(self.log_dir / "episodes.csv", EPISODE_FIELDS)
        self.stop_requested = False

    # -------------------------------------------------------------- checkpoints
    def save(self, name: str, with_replay=False):
        state = {"agent": self.agent.state_dict(), "iteration": self.iteration, "env_steps": self.env_steps,
                 "train_seconds": self.train_seconds, "curriculum": self.curriculum.state_dict(),
                 "level_names": [lv.name for lv in self.levels], "train_cfg": self.cfg, "env_cfg": self.env_cfg,
                 "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                         "torch": torch.get_rng_state(), "env": self.env.rng.bit_generator.state}}
        path = self.ckpt_dir / f"{name}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)
        if with_replay:
            rpath = self.ckpt_dir / "replay.pt"
            torch.save({"iteration": self.iteration, "replay": self.replay.state_dict()}, rpath.with_suffix(".tmp"))
            rpath.with_suffix(".tmp").replace(rpath)

    def load(self, path: Path):
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state["level_names"] != [lv.name for lv in self.levels]:
            raise SystemExit("curriculum levels differ from the checkpoint")
        self.agent.load_state_dict(state["agent"])
        self.iteration, self.env_steps = state["iteration"], state["env_steps"]
        self.train_seconds = state["train_seconds"]
        self.curriculum.load_state_dict(state["curriculum"])
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        self.env.rng.bit_generator.state = rng["env"]
        rpath = path.parent / "replay.pt"
        saved = torch.load(rpath, map_location="cpu", weights_only=False) if rpath.exists() else None
        if saved and state["env_cfg"]["reward"] != self.env_cfg["reward"]:
            print("reward weights changed since this checkpoint: stored rewards are stale, replay NOT restored")
            saved = None
        if saved and saved["iteration"] == self.iteration:
            self.replay.load_state_dict(saved["replay"])
            print(f"restored replay buffer ({self.replay.ptr} steps per env)")
        else:
            print("WARNING: no matching replay buffer; it will refill with the loaded policy before updates")
        print(f"resumed at iteration {self.iteration}, level {self.levels[self.curriculum.level].name}. "
              "Simulator episodes restart from reset.")

    # -------------------------------------------------------------- loop
    def train(self, minutes: float, max_iterations=None):
        cfg, env, agent = self.cfg, self.env, self.agent
        dev = self.device
        to_t = lambda x: torch.as_tensor(x, device=dev)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: setattr(self, "stop_requested", True))

        obs, critic = (to_t(x) for x in env.reset())
        dones = None
        recent = deque(maxlen=400)
        interval_eps, logs, terms, term_count = [], {}, {}, 0
        outside, acted = 0.0, 0
        start = last_log = last_ckpt = time.time()
        base_seconds, last_log_steps = self.train_seconds, self.env_steps
        warm = self.replay.ptr + cfg["learning_starts"]

        while time.time() - start < minutes * 60 and not self.stop_requested:
            if max_iterations and self.iteration >= max_iterations:
                break
            actions = agent.act(obs, dones, cfg["num_probe_envs"])
            outside += float((actions.abs() > 1).float().mean())
            acted += 1
            next_obs, reward, done, info = env.step(actions.cpu().numpy())
            raw = info["observations"]["raw"]
            n = env.num_envs
            self.replay.extend(TensorDict({
                "observations": obs, "actions": actions, "critic_observations": critic,
                "next": {"observations": to_t(raw["obs"]), "critic_observations": to_t(raw["critic_obs"]),
                         "rewards": to_t(reward), "dones": to_t(done), "truncations": to_t(info["time_outs"])},
            }, batch_size=(n,), device=dev))
            obs, critic, dones = to_t(next_obs), to_t(info["observations"]["critic"]), to_t(done)

            level_before = self.curriculum.level
            for ep in info["episodes"]:
                ep.update(iteration=self.iteration, env_steps=self.env_steps)
                self.episode_log.write(ep)
                recent.append(ep)
                interval_eps.append(ep)
                self.curriculum.record(ep, self.iteration)
            if self.curriculum.level != level_before:
                h = self.curriculum.history[-1]
                print(f"[curriculum] passed '{h['from']}' (probe success {h['success_rate']:.0%}) -> '{h['to']}' "
                      f"at iteration {self.iteration}", flush=True)
                self.train_seconds = base_seconds + time.time() - start
                self.save(f"passed_{level_before:02d}_{h['from']}")

            if self.replay.ptr > warm:
                logs = agent.update(self.replay, self.iteration)
            term_count += 1
            for k, v in info["reward_terms"].items():
                terms[k] = terms.get(k, 0.0) + v
            self.iteration += 1
            self.env_steps += n

            now = time.time()
            self.train_seconds = base_seconds + now - start
            if self.iteration % cfg["log_every"] == 0 and logs:
                self._log(interval_eps, recent, logs, {k: v / term_count for k, v in terms.items()},
                          outside / max(acted, 1),
                          (self.env_steps - last_log_steps) / (now - last_log))
                interval_eps, terms, term_count, outside, acted = [], {}, 0, 0.0, 0
                last_log, last_log_steps = now, self.env_steps
                if not all(np.isfinite(float(v)) for v in logs.values()):
                    self.save("diverged")
                    raise RuntimeError("non-finite learner values; state saved to diverged.pt")
            if now - last_ckpt > cfg["checkpoint_minutes"] * 60:
                self.save("latest")
                self.save(f"time_{int(self.train_seconds // 60):04d}min")
                last_ckpt = now

        self.save("latest", with_replay=True)
        summary = {"iterations": self.iteration, "env_steps": self.env_steps,
                   "train_minutes": self.train_seconds / 60, "interrupted": self.stop_requested,
                   "final_level": self.levels[self.curriculum.level].name,
                   "final_level_index": self.curriculum.level, "num_levels": len(self.levels),
                   "current_level_probe_success": self.curriculum.success_rate(),
                   "current_level_probe_episodes": len(self.curriculum.window),
                   "promotions": self.curriculum.history}
        (self.log_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
        env.close()
        return summary

    def _log(self, interval_eps, recent, logs, terms, outside, sps):
        eps = interval_eps if len(interval_eps) >= 10 else list(recent)[-100:]
        cur = self.curriculum.level
        probes = [e for e in recent if e["probe"] and e["level"] == cur]
        mean = lambda key, pool=eps: float(np.mean([e[key] for e in pool])) if pool else float("nan")
        at_level = [e for e in eps if e["level"] == cur]
        row = {"iteration": self.iteration, "env_steps": self.env_steps, "train_minutes": self.train_seconds / 60,
               "sps": sps, "level": cur, "level_name": self.levels[cur].name,
               "stage": self.levels[cur].stage, "episodes": len(interval_eps),
               "episode_return": mean("return"), "episode_length": mean("length"),
               "success_rate": mean("success"), "fall_rate": mean("fell"),
               "probe_success_rate": self.curriculum.success_rate(), "probe_episodes": len(self.curriculum.window),
               "probe_return": mean("return", probes), "probe_length": mean("length", probes),
               "level_steps_up": mean("steps_up", at_level), "level_steps_down": mean("steps_down", at_level),
               "mean_tilt_deg": mean("mean_tilt_deg"), "foot_slip_m_s": mean("foot_slip_m_s"),
               "action_delta": mean("action_delta"), "energy_per_s": float(np.mean(
                   [e["energy_J"] / e["time_s"] for e in eps])) if eps else float("nan"),
               "lin_vel_error": mean("lin_vel_error"), "yaw_rate_error": mean("yaw_rate_error"),
               "actions_outside_unit_frac": outside}
        row.update({k: float(v) for k, v in logs.items()})
        names = list(self.env.cfg["reward"])
        row.update({f"r_{k}": terms.get(k, 0.0) for k in names if not k.startswith("once_")})
        self.metrics_log.write(row)
        print(f"it {self.iteration:7d} | {self.env_steps / 1e6:6.2f}M | {self.train_seconds / 60:6.1f} min | "
              f"{sps:5.0f} sps | {row['level_name']:>20} | ret {row['episode_return']:6.2f} | "
              f"len {row['episode_length']:6.0f} | fall {row['fall_rate']:4.0%} | probe ok "
              f"{row['probe_success_rate']:4.0%} ({row['probe_episodes']}) | q-loss {row['critic_loss']:.2f}", flush=True)
