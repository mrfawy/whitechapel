from thoth.agents.paths import checkpointPath
from thoth.agents.spec import isCheckpoint
from thoth.core.game import Game
from thoth.core.policy_registry import POLICIES
from thoth.core.seats import populations
from thoth.core.side import Side


def agentSide(game: Game, spec: str, side: str | None = None) -> Side:
    """The side an agent named on its own plays, where nothing around it says
    (a command given agents to measure): `side` when given; else a
    checkpoint's own, and a bot's the one population with a bot of its name
    (in a symmetric game the one population). A name both populations have a
    bot of needs `side`: ValueError saying so, and for a name nobody has."""
    if side is not None:
        return game.side(side)
    if isCheckpoint(spec):
        from thoth.agents.checkpoint import Checkpoint  # torch only for a checkpoint: a bot's side needs none

        return game.side(Checkpoint.load(checkpointPath(spec)).side)
    sides = [population for population in populations(game) if spec in POLICIES.names(population)]
    if not sides:
        raise ValueError(f"{spec}: no checkpoint, and no bot of {game.name} by that name")
    if len(sides) > 1:
        raise ValueError(f"{spec} is a bot of {' and '.join(s.value for s in sides)}: say which with --side")
    return sides[0]
