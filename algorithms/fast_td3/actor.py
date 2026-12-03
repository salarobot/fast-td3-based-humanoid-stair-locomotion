"""Actor: the official deterministic tanh policy with per-environment mixed noise (unchanged)."""
from .official.fast_td3 import Actor

__all__ = ["Actor"]
