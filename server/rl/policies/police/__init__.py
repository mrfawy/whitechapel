"""The police's scripted policies, by the name used on the command line."""

from functools import partial

from rl.policies.police.heuristic import HeuristicPolice
from rl.policies.random_policy import RandomPolicy
from rl.side import Side

POLICE_POLICIES = {
    "random": partial(RandomPolicy, Side.police),
    "heuristic": HeuristicPolice,
}
