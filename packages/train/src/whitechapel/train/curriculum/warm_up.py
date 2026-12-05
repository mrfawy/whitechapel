from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.stages import warmUpStage
from whitechapel.train.imports import importsBySide


def warmUp(game: Game, name: str, networks: dict[Side, NetworkSpec], imports: list[str], seed: int = 0) -> None:
    """Warm-up `name` (doc/rl-review.md R6.6) for each side in `networks`, in
    their order: a new network of that shape copies the side's import, or its
    sensible bot without one. A side done before is kept."""
    bySide = importsBySide(game, imports)
    for side, network in networks.items():
        Curriculum(game, name, side, warmUpStage(game, side).withImports(side, bySide), network, seed).run()
