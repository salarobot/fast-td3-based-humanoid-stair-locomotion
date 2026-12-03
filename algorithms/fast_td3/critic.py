"""Critic: the official twin categorical (C51) Q-networks (unchanged)."""
from .official.fast_td3 import Critic, DistributionalQNetwork

__all__ = ["Critic", "DistributionalQNetwork"]
