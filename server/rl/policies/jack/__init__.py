"""Jack's scripted policies, by the name used on the command line."""

from functools import partial

from rl.common import Side
from rl.policies.jack.evasive import EvasiveJack
from rl.policies.jack.shortest_path import ShortestPathJack
from rl.policies.jack.wander import WanderJack
from rl.policies.uniform import RandomPolicy

JACK_POLICIES = {
    "random": partial(RandomPolicy, Side.jack),
    "shortest_path": ShortestPathJack,
    "wander": WanderJack,
    "evasive": EvasiveJack,
}
