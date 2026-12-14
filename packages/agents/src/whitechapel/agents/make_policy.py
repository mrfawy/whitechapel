from whitechapel.agents.paths import checkpointPath
from whitechapel.agents.spec import isCheckpoint
from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.side import Side


def makePolicy(game: Game, side: Side, spec: str, *, greedy: bool = False) -> Policy:
    """A policy for `side` of `game`, from a spec as configs and flags give it:
    a checkpoint (.pt) is loaded; anything else is a scripted policy's name, as
    the game registers it for the side (core/policy_registry.py).

    greedy: a trained policy takes its most likely action (it samples otherwise,
    as in training); scripted policies ignore it."""
    if not isCheckpoint(spec):
        return POLICIES.make(side, spec)
    from whitechapel.agents.trained_policy import (
        TrainedPolicy,  # torch only for a checkpoint: a game of bots runs without it
    )

    return TrainedPolicy(game, checkpointPath(spec), side, greedy=greedy)
