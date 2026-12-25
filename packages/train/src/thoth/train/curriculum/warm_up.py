from collections.abc import Mapping

from thoth.core.game import Game
from thoth.core.side import Side
from thoth.train.curriculum.curriculum import Curriculum
from thoth.train.curriculum.stages import warmUpRun
from thoth.train.curriculum.warm_up_side import WarmUpSide


def warmUp(
    game: Game, name: str, sides: Mapping[Side, WarmUpSide], pools: Mapping[str, tuple[str, ...]], seed: int = 0
) -> None:
    """Warm-up `name` (doc/rl-review.md R6.6) for each side in `sides`, in their
    order: a new network of its shape copies the side's teacher, against the
    other side's pool (`pools`, by side value), its auxiliary heads (if its
    shape has them) learning their targets alongside. A side done before is kept."""
    for side, warm in sides.items():
        Curriculum(game, name, warmUpRun(game, side, warm, pools.get(side.opponent.value, ()), seed)).run()
