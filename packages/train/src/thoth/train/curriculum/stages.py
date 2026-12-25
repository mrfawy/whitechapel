"""What each side's warm-up is: an imitate run."""

from thoth.core.game import Game
from thoth.core.seats import rivalOf
from thoth.core.side import Side
from thoth.train.curriculum.warm_up_side import WarmUpSide
from thoth.train.objective import Objective
from thoth.train.train_config import TrainConfig
from thoth.train.weighted_opponent import WeightedOpponent

GAMES_PER_OPPONENT = 100  # the copy's evaluation: as many games against each of the pool, and its teacher's too


def warmUpRun(game: Game, side: Side, warm: WarmUpSide, pool: tuple[str, ...], seed: int) -> TrainConfig:
    """The side's warm-up run: a new network of its shape copies the side's
    teacher, from the teacher's games against its rivals' `pool` (in turn: the
    other side's, or in a symmetric game its own, in either seat), recorded as
    the game says (`Game.warmUp`), and is evaluated against the pool. One
    teacher a side: copying two would blend their moves into a play that
    switches plans mid-game."""
    if warm.imitate.teacher is None:
        raise ValueError(f"the warm-up needs a {side.value} teacher: set teacher in the [{side.value}.imitate] table")
    if not pool:
        rival = rivalOf(game, side).value
        raise ValueError(
            f"the {side.value} teacher plays the {rival} pool, and it has none: set pool in the [{rival}] table"
        )
    return TrainConfig(
        side=side,
        objective=Objective.imitate,
        trainingOpponents=tuple(WeightedOpponent(spec) for spec in pool),
        episode=game.episodes[-1],
        evalGames=GAMES_PER_OPPONENT * len(pool),
        seed=seed,
        rewards=warm.rewards,
        network=warm.network,
        imitate=warm.imitate,
        auxiliary=warm.auxiliary,
    )
