"""Official SimpleReplayBuffer plus correction D1 (n-step only) and save/restore."""
import torch

from .official.fast_td3_utils import SimpleReplayBuffer

TENSORS = ["observations", "actions", "rewards", "dones", "truncations", "next_observations",
           "privileged_observations", "next_privileged_observations"]


class ReplayBuffer(SimpleReplayBuffer):
    """Critic observations are [actor obs, privileged]; the shared part is stored once."""

    def __init__(self, n_env, buffer_size, n_obs, n_act, n_critic_obs, n_steps=1, gamma=0.97, device="cpu"):
        super().__init__(n_env=n_env, buffer_size=buffer_size, n_obs=n_obs, n_act=n_act,
                         n_critic_obs=n_critic_obs, asymmetric_obs=True, playground_mode=True,
                         n_steps=n_steps, gamma=gamma, device=torch.device(device))

    def nbytes(self) -> int:
        return sum(getattr(self, n).numel() * getattr(self, n).element_size() for n in TENSORS)

    @torch.no_grad()
    def sample(self, batch_size: int):
        """1-step: official code path. n-step: D1 fix - a window ends at done, truncation
        OR the newest stored transition, and rewards, discount count and bootstrap
        observation all use that same end."""
        if self.n_steps == 1:
            return super().sample(batch_size)
        n_env, size, n = self.n_env, self.buffer_size, self.n_steps
        filled = min(self.ptr, size)
        # uniform over the filled region (starts near the newest entry give shorter windows)
        start = torch.randint(0, filled, (n_env, batch_size), device=self.device)
        offsets = torch.arange(n, device=self.device)
        window = (start[..., None] + offsets) % size
        env = torch.arange(n_env, device=self.device)[:, None, None]
        newest = (self.ptr - 1) % size
        ends = (self.dones[env, window] > 0) | (self.truncations[env, window] > 0) | (window == newest)
        previously_ended = torch.cat([torch.zeros_like(ends[..., :1]), ends[..., :-1]], -1)
        valid = (torch.cumsum(previously_ended.int(), -1) == 0).float()
        count = valid.sum(-1).long()
        discounts = self.gamma ** offsets.float()
        rewards = (self.rewards[env, window] * valid * discounts).sum(-1)
        last = window.gather(-1, (count - 1)[..., None]).squeeze(-1)
        env2 = env[..., 0]

        flat = lambda x: x.reshape(n_env * batch_size, *x.shape[2:])
        obs = flat(self.observations[env2, start])
        next_obs = flat(self.next_observations[env2, last])
        return _make_batch(
            obs, flat(self.actions[env2, start]), flat(rewards), flat(self.dones[env2, last]),
            flat(self.truncations[env2, last]), next_obs, flat(count),
            torch.cat([obs, flat(self.privileged_observations[env2, start])], 1),
            torch.cat([next_obs, flat(self.next_privileged_observations[env2, last])], 1))

    def state_dict(self):
        filled = min(self.ptr, self.buffer_size)
        return {"ptr": self.ptr, **{n: getattr(self, n)[:, :filled].clone() for n in TENSORS}}

    def load_state_dict(self, state):
        filled = state["observations"].shape[1]
        if state["observations"].shape[0] != self.n_env or filled > self.buffer_size:
            raise ValueError("saved replay does not fit this buffer (num_envs / buffer_size changed)")
        if filled < min(state["ptr"], self.buffer_size) or (state["ptr"] > filled and filled != self.buffer_size):
            raise ValueError("a wrapped replay buffer can only be restored with the same buffer_size")
        for n in TENSORS:
            getattr(self, n)[:, :filled] = state[n].to(self.device)
        self.ptr = state["ptr"]


def _make_batch(obs, act, rew, done, trunc, next_obs, n_eff, critic, next_critic):
    from tensordict import TensorDict

    return TensorDict({"observations": obs, "actions": act, "critic_observations": critic,
                       "next": {"rewards": rew, "dones": done, "truncations": trunc,
                                "observations": next_obs, "effective_n_steps": n_eff,
                                "critic_observations": next_critic}},
                      batch_size=obs.shape[0])
