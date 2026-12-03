"""Parity of our agent with the OFFICIAL train.py update functions, and the corrections."""
import ast
import copy
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch.amp import GradScaler, autocast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.fast_td3.agent import FastTD3Agent  # noqa: E402
from algorithms.fast_td3.replay_buffer import ReplayBuffer  # noqa: E402

OFFICIAL = ROOT / "algorithms/fast_td3/official"
TRAIN_PY = ROOT / "references/FastTD3/fast_td3/train.py"
CFG = dict(init_scale=0.01, actor_hidden_dim=64, critic_hidden_dim=64, std_min=0.001, std_max=0.4,
           num_atoms=101, v_min=-10.0, v_max=10.0, critic_lr=3e-4, actor_lr=3e-4, weight_decay=0.1,
           policy_noise=0.001, noise_clip=0.5, gamma=0.97, tau=0.1, use_cdq=True, num_updates=2,
           policy_frequency=2, batch_size=64, amp=False)


def test_vendored_files_are_unmodified():
    for line in (OFFICIAL / "SHA256SUMS").read_text().split("\n"):
        if line:
            digest, name = line.split()
            assert hashlib.sha256((OFFICIAL / name).read_bytes()).hexdigest() == digest
            upstream = ROOT / "references/FastTD3/fast_td3" / name
            if upstream.exists():
                assert upstream.read_bytes() == (OFFICIAL / name).read_bytes()


def official_update_functions(namespace):
    """Compile the nested update functions straight out of the official train.py."""
    main = next(n for n in ast.parse(TRAIN_PY.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "main")
    wanted = [n for n in main.body if isinstance(n, ast.FunctionDef)
              and n.name in ("update_main", "update_pol", "soft_update")]
    assert len(wanted) == 3
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(TRAIN_PY), "exec"), namespace)
    return namespace


@pytest.mark.skipif(not TRAIN_PY.exists(), reason="official reference clone not present")
def test_updates_are_identical_to_official_train_py():
    torch.manual_seed(0)
    ours = FastTD3Agent(12, 20, 4, 8, CFG)
    ref = copy.deepcopy(ours)
    args = SimpleNamespace(gamma=0.97, use_cdq=True, disable_bootstrap=False, use_grad_norm_clipping=False,
                           max_grad_norm=0.0)
    ns = dict(torch=torch, F=F, autocast=autocast, amp_enabled=False, amp_device_type="cpu",
              amp_dtype=torch.bfloat16, device=torch.device("cpu"), args=args,
              envs=SimpleNamespace(asymmetric_obs=True), actor=ref.actor, qnet=ref.qnet,
              qnet_target=ref.qnet_target, q_optimizer=ref.q_opt, actor_optimizer=ref.actor_opt,
              scaler=GradScaler(enabled=False), policy_noise=0.001, noise_clip=0.5,
              action_low=-1.0, action_high=1.0)
    official_update_functions(ns)

    gen = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=gen)
    for step in range(6):
        batch = TensorDict({
            "observations": r(64, 12), "critic_observations": r(64, 20), "actions": r(64, 4),
            "next": {"observations": r(64, 12), "critic_observations": r(64, 20), "rewards": r(64),
                     "dones": (r(64) > 0.8).long(), "truncations": (r(64) > 1.2).long(),
                     "effective_n_steps": torch.ones(64, dtype=torch.long)}}, batch_size=64)
        torch.manual_seed(100 + step)
        mine = ours.update_critic(batch.clone())
        torch.manual_seed(100 + step)
        theirs = ns["update_main"](batch.clone(), {})
        assert torch.equal(mine["critic_loss"], theirs["qf_loss"])
        if step % 2 == 1:
            a = ours.update_actor(batch.clone())
            b = ns["update_pol"](batch.clone(), {})
            assert torch.equal(a["actor_loss"], b["actor_loss"])
        ours.soft_update()
        ns["soft_update"](ref.qnet, ref.qnet_target, 0.1)
    for name in ["actor", "qnet", "qnet_target"]:
        for p, q in zip(getattr(ours, name).parameters(), getattr(ref, name).parameters()):
            assert torch.equal(p, q), name


@pytest.mark.parametrize("n,f", [(2, 2), (4, 2), (8, 2), (4, 4)])
def test_policy_schedule_matches_official_for_working_settings(n, f):
    assert [FastTD3Agent.actor_due(i, n, f, 0) for i in range(n)] == [i % f == 1 for i in range(n)]


def test_fix_d2_policy_frequency_one_updates_actor_every_time():
    assert all(FastTD3Agent.actor_due(i, 4, 1, 0) for i in range(4))


def fill(rb, total, terminate=(), truncate=()):
    for t in range(total):
        done = int(t in terminate or t in truncate)
        obs = torch.full((rb.n_env, rb.n_obs), float(t))
        rb.extend(TensorDict({
            "observations": obs, "actions": torch.zeros(rb.n_env, rb.n_act),
            "critic_observations": torch.cat([obs, obs + 0.5], 1),
            "next": {"observations": obs + 1, "critic_observations": torch.cat([obs + 1, obs + 1.5], 1),
                     "rewards": torch.full((rb.n_env,), float(t + 1)),
                     "dones": torch.full((rb.n_env,), done),
                     "truncations": torch.full((rb.n_env,), int(t in truncate))}}, batch_size=(rb.n_env,)))


@pytest.mark.parametrize("total", [6, 20, 23])
def test_fix_d1_nstep_matches_brute_force_before_and_after_wrap(total):
    torch.manual_seed(0)
    rb = ReplayBuffer(2, 8, 1, 1, 2, n_steps=3, gamma=0.5)
    ends = {6, 17}
    fill(rb, total, terminate={6}, truncate={17})
    batch = rb.sample(800)
    for i in range(batch.batch_size[0]):
        t = int(batch["observations"][i, 0])
        ret, k = 0.0, 0
        while k < 3:
            ret += 0.5 ** k * (t + k + 1)
            k += 1
            if (t + k - 1) in ends or (t + k - 1) == total - 1:
                break
        nxt = batch["next"]
        assert float(nxt["rewards"][i]) == pytest.approx(ret)
        assert int(nxt["effective_n_steps"][i]) == k
        assert float(nxt["observations"][i, 0]) == t + k
        assert nxt["critic_observations"][i].tolist() == [t + k, t + k + 0.5]
        assert batch["critic_observations"][i].tolist() == [t, t + 0.5]


def test_one_step_replay_keeps_actor_and_critic_observations_aligned():
    torch.manual_seed(0)
    rb = ReplayBuffer(3, 16, 2, 1, 4)
    fill(rb, 40)
    b = rb.sample(50)
    assert torch.equal(b["critic_observations"], torch.cat([b["observations"], b["observations"] + 0.5], 1))
    assert torch.equal(b["next"]["observations"], b["observations"] + 1)


def test_fix_d3_checkpoint_round_trip_continues_identically(tmp_path):
    torch.manual_seed(0)
    a = FastTD3Agent(2, 4, 1, 3, CFG)
    rb = ReplayBuffer(3, 16, 2, 1, 4)
    fill(rb, 30)
    for it in range(3):
        a.update(rb, it)
    torch.save({"agent": a.state_dict(), "replay": rb.state_dict(), "rng": torch.get_rng_state()}, tmp_path / "c.pt")
    for it in range(3, 6):
        a.update(rb, it)
    state = torch.load(tmp_path / "c.pt", weights_only=False)
    torch.manual_seed(999)
    b = FastTD3Agent(2, 4, 1, 3, CFG)
    rb2 = ReplayBuffer(3, 16, 2, 1, 4)
    b.load_state_dict(state["agent"])
    rb2.load_state_dict(state["replay"])
    torch.set_rng_state(state["rng"])
    for it in range(3, 6):
        b.update(rb2, it)
    for name in FastTD3Agent.MODULES:
        for x, y in zip(getattr(a, name).state_dict().values(), getattr(b, name).state_dict().values()):
            assert torch.equal(x, y), name


def test_agent_learns_a_one_step_control_problem():
    """Reward -|a - obs[:2]|^2: the deterministic policy must approach a = obs."""
    torch.manual_seed(0)
    cfg = dict(CFG, batch_size=512, gamma=0.0, v_min=-5.0, v_max=1.0, std_min=0.2, std_max=0.6)
    agent = FastTD3Agent(2, 2 + 1, 2, 64, cfg)
    rb = ReplayBuffer(64, 256, 2, 2, 3, gamma=0.0)
    target = lambda o: 0.6 * o
    error = lambda: float(((agent.act_deterministic(test) - target(test)) ** 2).mean())
    test = torch.rand(256, 2) * 2 - 1
    before = None
    for it in range(450):
        obs = torch.rand(64, 2) * 2 - 1
        act = agent.act(obs)
        rew = -((act.clamp(-1, 1) - target(obs)) ** 2).sum(1)
        critic = torch.cat([obs, torch.zeros(64, 1)], 1)
        rb.extend(TensorDict({"observations": obs, "actions": act, "critic_observations": critic,
                              "next": {"observations": obs, "critic_observations": critic, "rewards": rew,
                                       "dones": torch.ones(64, dtype=torch.long),
                                       "truncations": torch.zeros(64, dtype=torch.long)}}, batch_size=(64,)))
        if it >= 10:
            if before is None:
                before = error()
            agent.update(rb, it)
    after = error()
    print(f"policy MSE {before:.4f} -> {after:.4f}")
    assert after < 0.02 and after < before / 5
