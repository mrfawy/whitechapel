"""The police's scripted policies, by the name used on the command line."""

from functools import partial

from whitechapel.env.rl.policies.police.heuristic import HeuristicPolice
from whitechapel.env.rl.policies.random_policy import RandomPolicy
from whitechapel.env.rl.side import Side

POLICE_POLICIES = {
    "random": partial(RandomPolicy, Side.police),
    "heuristic": HeuristicPolice,
}
