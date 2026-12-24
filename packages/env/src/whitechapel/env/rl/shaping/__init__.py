"""Reward shaping (doc/rl-review.md R5): one Shaper class per formula, each made
of the terms (terms.py) and registered by side and name (shaper_registry.py).
Importing this package registers them all: the env package names it in the
"whitechapel.shapers" entry points."""

from whitechapel.env.rl.shaping.jack_home import JackHome
from whitechapel.env.rl.shaping.no_shaping import NoShaping
from whitechapel.env.rl.shaping.police_block import PoliceBlock
from whitechapel.env.rl.shaping.police_intercept import PoliceIntercept
from whitechapel.env.rl.shaping.police_pursuit import PolicePursuit
from whitechapel.env.rl.shaping.police_route import PoliceRoute
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS

__all__ = [
    "SHAPERS",
    "JackHome",
    "NoShaping",
    "PoliceBlock",
    "PoliceIntercept",
    "PolicePursuit",
    "PoliceRoute",
    "Shaper",
]
