"""What each side's warm-up is (doc/rl-review.md R6.6): an imitate run."""

from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.curriculum.warm_up_side import WarmUpSide
from whitechapel.train.objective import Objective
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.weighted_opponent import WeightedOpponent

GAMES_PER_OPPONENT = 100  # the copy's evaluation: as many games against each of the pool, and its teacher's too


def warmUpRun(game: Game, side: Side, warm: WarmUpSide, pool: tuple[str, ...], seed: int) -> TrainConfig:
    """The side's warm-up run: a new network of its shape copies the side's
    teacher, from the teacher's games against the other side's `pool` (in
    turn), recorded as the game says (`Game.warmUp`), and is evaluated against
    the pool. One teacher a side: copying two would blend their moves into a
    play that switches plans mid-game."""
    if warm.imitate.teacher is None:
        raise ValueError(f"the warm-up needs a {side.value} teacher: set teacher in the [{side.value}.imitate] table")
    if not pool:
        raise ValueError(
            f"the {side.value} teacher plays the {side.opponent.value} pool, and it has none: "
            f"set pool in the [{side.opponent.value}] table"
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
