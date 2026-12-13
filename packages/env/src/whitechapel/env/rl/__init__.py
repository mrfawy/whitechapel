"""The game as a learning environment (PettingZoo). Importing it registers the
game's scripted policies by name (env/rl/policies/, core/policy_registry.py)."""

from whitechapel.env.rl import policies

__all__ = ["policies"]
