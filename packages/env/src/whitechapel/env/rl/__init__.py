"""The game as a learning environment (PettingZoo), and Whitechapel's plugin
(core/plugins.py): importing it registers the game (whitechapel_game.py) and its
scripted policies (policies/) by name."""

from whitechapel.env.rl import policies, whitechapel_game

__all__ = ["policies", "whitechapel_game"]
