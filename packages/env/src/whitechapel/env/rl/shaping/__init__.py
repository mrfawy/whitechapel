"""Reward shaping (doc/rl-review.md R5): one Shaper class per shaping function."""

from whitechapel.env.rl.shaping.jack_hideout_distance import JackHideoutDistance
from whitechapel.env.rl.shaping.police_block import PoliceBlock
from whitechapel.env.rl.shaping.police_hideout_belief import PoliceHideoutBelief
from whitechapel.env.rl.shaping.police_interception import PoliceInterception
from whitechapel.env.rl.shaping.police_jack_distance import PoliceJackDistance
from whitechapel.env.rl.shaping.police_location_belief import PoliceLocationBelief
from whitechapel.env.rl.shaping.police_route_distance import PoliceRouteDistance
from whitechapel.env.rl.shaping.shaper import Shaper

__all__ = [
    "JackHideoutDistance",
    "PoliceBlock",
    "PoliceHideoutBelief",
    "PoliceInterception",
    "PoliceJackDistance",
    "PoliceLocationBelief",
    "PoliceRouteDistance",
    "Shaper",
]
