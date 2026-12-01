"""Jack's scripted policies, by the name used on the command line."""

from functools import partial

from rl.policies.jack.evasive import EvasiveJack
from rl.policies.jack.shortest_path import ShortestPathJack
from rl.policies.jack.wander import WanderJack
from rl.policies.random_policy import RandomPolicy
from rl.side import Side

JACK_POLICIES = {
    "random": partial(RandomPolicy, Side.jack),
    "shortest_path": ShortestPathJack,
    "wander": WanderJack,
    "evasive": EvasiveJack,
}
