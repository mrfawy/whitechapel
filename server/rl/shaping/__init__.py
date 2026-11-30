"""Reward shaping (doc/rl-review.md R5): one Shaper class per shaping function."""

from rl.shaping.jack_hideout_distance import JackHideoutDistance
from rl.shaping.police_hideout_belief import PoliceHideoutBelief
from rl.shaping.police_jack_distance import PoliceJackDistance
from rl.shaping.police_location_belief import PoliceLocationBelief
from rl.shaping.shaper import Shaper

__all__ = ["JackHideoutDistance", "PoliceHideoutBelief", "PoliceJackDistance", "PoliceLocationBelief", "Shaper"]
