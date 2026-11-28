"""The police's scripted policies, by the name used on the command line."""

from functools import partial

from rl.common import Side
from rl.policies.police.heuristic import HeuristicPolice
from rl.policies.uniform import RandomPolicy

POLICE_POLICIES = {
    "random": partial(RandomPolicy, Side.police),
    "heuristic": HeuristicPolice,
}
