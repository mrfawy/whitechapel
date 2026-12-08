"""Jack's scripted policies, by the name used on the command line."""

from functools import partial

from whitechapel.env.rl.policies.jack.evasive import EvasiveJack
from whitechapel.env.rl.policies.jack.shortest_path import ShortestPathJack
from whitechapel.env.rl.policies.jack.wander import WanderJack
from whitechapel.env.rl.policies.random_policy import RandomPolicy
from whitechapel.env.rl.side import Side

JACK_POLICIES = {
    "random": partial(RandomPolicy, Side.jack),
    "shortest_path": ShortestPathJack,
    "wander": WanderJack,
    "evasive": EvasiveJack,
}
