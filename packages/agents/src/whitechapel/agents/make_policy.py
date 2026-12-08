from whitechapel.agents.paths import checkpointPath
from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.core.side import Side


def makePolicy(game: Game, side: Side, spec: str, greedy: bool = False) -> Policy:
    """A policy for `side` of `game`: a checkpoint (.pt), or one of the game's
    scripted policies by name.

    greedy: a trained policy takes its most likely action (it samples otherwise,
    as in training); scripted policies ignore it."""
    if not spec.endswith(".pt"):
        return game.bot(side, spec)
    from whitechapel.agents.trained_policy import (
        TrainedPolicy,  # torch only for a checkpoint: a game of bots runs without it
    )

    return TrainedPolicy(game, checkpointPath(spec), side, greedy=greedy)
