"""FastTD3 agent. Update rules mirror update_main / update_pol / soft_update in the
official fast_td3/train.py; tests/test_fasttd3.py runs those official functions
side by side with these and requires identical parameters.

Kept from the official code: no target actor; target critic updated after every
critic step; clipped double-Q picks a whole distribution; stored exploration
actions are not clipped; the observation normaliser also updates on replay batches.
Correction D2: with policy_frequency=1 the actor is now updated (default schedule unchanged).
"""
import copy

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

from .actor import Actor
from .critic import Critic
from .official.fast_td3_utils import EmpiricalNormalization


class FastTD3Agent:
    def __init__(self, n_obs, n_critic_obs, n_act, num_envs, cfg: dict, device="cpu"):
        self.cfg, self.device = cfg, torch.device(device)
        self.dims = {"n_obs": n_obs, "n_critic_obs": n_critic_obs, "n_act": n_act}
        dev = self.device
        self.amp = bool(cfg.get("amp", False)) and dev.type == "cuda"

        self.actor = Actor(n_obs=n_obs, n_act=n_act, num_envs=num_envs, init_scale=cfg["init_scale"],
                           hidden_dim=cfg["actor_hidden_dim"], std_min=cfg["std_min"],
                           std_max=cfg["std_max"], device=dev)
        kw = dict(n_obs=n_critic_obs, n_act=n_act, num_atoms=cfg["num_atoms"], v_min=cfg["v_min"],
                  v_max=cfg["v_max"], hidden_dim=cfg["critic_hidden_dim"], sim_type="",
                  sim_dimension=64, seq_len=8, device=dev)
        self.qnet = Critic(**kw)
        self.qnet_target = Critic(**kw)
        self.qnet_target.load_state_dict(self.qnet.state_dict())
        self.q_opt = torch.optim.AdamW(self.qnet.parameters(), lr=cfg["critic_lr"], weight_decay=cfg["weight_decay"])
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=cfg["actor_lr"], weight_decay=cfg["weight_decay"])
        self.scaler = GradScaler(enabled=False)  # bf16 needs no loss scaling
        self.obs_normalizer = EmpiricalNormalization(shape=n_obs, device=dev)
        self.critic_obs_normalizer = EmpiricalNormalization(shape=n_critic_obs, device=dev)

    def _autocast(self):
        return autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    @torch.no_grad()
    def act(self, obs, dones=None, num_probes=0, update_stats=True):
        """Exploration actions; the first `num_probes` environments act without noise."""
        with self._autocast():
            norm = self.obs_normalizer(obs, update=update_stats)
            actions = self.actor.explore(norm, dones=dones)
            if num_probes:
                actions[:num_probes] = self.actor(norm[:num_probes])
        return actions.float()

    @torch.no_grad()
    def act_deterministic(self, obs):
        with self._autocast():
            return self.actor(self.obs_normalizer(obs, update=False)).float()

    def update_critic(self, data):
        cfg = self.cfg
        with self._autocast():
            next_obs = data["next"]["observations"]
            next_critic = data["next"]["critic_observations"]
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            bootstrap = (truncations | ~dones).float()
            noise = torch.randn_like(actions).mul(cfg["policy_noise"]).clamp(-cfg["noise_clip"], cfg["noise_clip"])
            next_actions = (self.actor(next_obs) + noise).clamp(-1.0, 1.0)
            discount = cfg["gamma"] ** data["next"]["effective_n_steps"]
            with torch.no_grad():
                p1, p2 = self.qnet_target.projection(next_critic, next_actions, rewards, bootstrap, discount)
                v1, v2 = self.qnet_target.get_value(p1), self.qnet_target.get_value(p2)
                if cfg["use_cdq"]:
                    p1 = p2 = torch.where(v1.unsqueeze(1) < v2.unsqueeze(1), p1, p2)
            q1, q2 = self.qnet(data["critic_observations"], actions)
            loss = (-torch.sum(p1 * F.log_softmax(q1, dim=1), dim=1).mean()
                    - torch.sum(p2 * F.log_softmax(q2, dim=1), dim=1).mean())
        self.q_opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.q_opt)
        self.scaler.update()
        with torch.no_grad():
            edge = (p1[:, 0] + p1[:, -1]).mean()  # target mass at the support edges
        return {"critic_loss": loss.detach(), "target_q_max": v1.max(), "target_q_min": v1.min(),
                "target_edge_mass": edge}

    def update_actor(self, data):
        with self._autocast():
            q1, q2 = self.qnet(data["critic_observations"], self.actor(data["observations"]))
            v1 = self.qnet.get_value(F.softmax(q1, dim=1))
            v2 = self.qnet.get_value(F.softmax(q2, dim=1))
            value = torch.minimum(v1, v2) if self.cfg["use_cdq"] else (v1 + v2) / 2.0
            loss = -value.mean()
        self.actor_opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.actor_opt)
        self.scaler.update()
        return {"actor_loss": loss.detach()}

    @torch.no_grad()
    def soft_update(self):
        src = [p.data for p in self.qnet.parameters()]
        tgt = [p.data for p in self.qnet_target.parameters()]
        torch._foreach_mul_(tgt, 1.0 - self.cfg["tau"])
        torch._foreach_add_(tgt, src, alpha=self.cfg["tau"])

    @staticmethod
    def actor_due(i, num_updates, policy_frequency, iteration):
        """Official schedule; `1 % f` (instead of 1) is correction D2."""
        if num_updates > 1:
            return i % policy_frequency == 1 % policy_frequency
        return iteration % policy_frequency == 0

    def update(self, replay, iteration):
        cfg, logs = self.cfg, {}
        per_env = max(1, cfg["batch_size"] // replay.n_env)
        for i in range(cfg["num_updates"]):
            data = replay.sample(per_env)
            data["observations"] = self.obs_normalizer(data["observations"])
            data["next"]["observations"] = self.obs_normalizer(data["next"]["observations"])
            data["critic_observations"] = self.critic_obs_normalizer(data["critic_observations"])
            data["next"]["critic_observations"] = self.critic_obs_normalizer(data["next"]["critic_observations"])
            logs.update(self.update_critic(data))
            if self.actor_due(i, cfg["num_updates"], cfg["policy_frequency"], iteration):
                logs.update(self.update_actor(data))
            self.soft_update()
        return logs

    MODULES = ["actor", "qnet", "qnet_target", "obs_normalizer", "critic_obs_normalizer"]

    def state_dict(self):
        out = {f"{n}_state_dict": getattr(self, n).state_dict() for n in self.MODULES}
        out.update(q_opt=self.q_opt.state_dict(), actor_opt=self.actor_opt.state_dict(),
                   scaler=self.scaler.state_dict(), dims=self.dims, agent_cfg=copy.deepcopy(self.cfg))
        return out

    def load_state_dict(self, state):
        if state["dims"] != self.dims:
            raise ValueError(f"checkpoint dimensions {state['dims']} do not match {self.dims}")
        for n in self.MODULES:
            sd = dict(state[f"{n}_state_dict"])
            if n == "actor" and sd["noise_scales"].shape != self.actor.noise_scales.shape:
                sd["noise_scales"] = self.actor.noise_scales  # different num_envs
            getattr(self, n).load_state_dict(sd)
        self.q_opt.load_state_dict(state["q_opt"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        if state["scaler"]:
            self.scaler.load_state_dict(state["scaler"])


class DeterministicPolicy:
    """Noise-free actor + observation normaliser loaded from a checkpoint (for evaluation)."""

    def __init__(self, checkpoint, device="cpu"):
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        agent_state = state["agent"]
        cfg, dims = agent_state["agent_cfg"], agent_state["dims"]
        n_envs = agent_state["actor_state_dict"]["noise_scales"].shape[0]
        self.actor = Actor(n_obs=dims["n_obs"], n_act=dims["n_act"], num_envs=n_envs, init_scale=cfg["init_scale"],
                           hidden_dim=cfg["actor_hidden_dim"], std_min=cfg["std_min"], std_max=cfg["std_max"],
                           device=torch.device(device))
        self.actor.load_state_dict(agent_state["actor_state_dict"])
        self.norm = EmpiricalNormalization(shape=dims["n_obs"], device=torch.device(device))
        self.norm.load_state_dict(agent_state["obs_normalizer_state_dict"])
        self.actor.eval(), self.norm.eval()
        self.info = {k: state[k] for k in ("iteration", "env_steps", "curriculum", "train_seconds")}
        self.dims, self.device = dims, device

    @torch.no_grad()
    def __call__(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        return self.actor(self.norm(x, update=False)).cpu().numpy()
