from agents.networks import NetworkSpec
from core.game import Game
from core.side import Side
from training.curriculum.curriculum import Curriculum
from training.curriculum.stages import warmUpStage
from training.imports import importsBySide


def warmUp(game: Game, name: str, networks: dict[Side, NetworkSpec], imports: list[str], seed: int = 0) -> None:
    """Warm-up `name` (doc/rl-review.md R6.6) for each side in `networks`, in
    their order: a new network of that shape copies the side's import, or its
    sensible bot without one. A side done before is kept."""
    bySide = importsBySide(game, imports)
    for side, network in networks.items():
        Curriculum(game, name, side, warmUpStage(game, side).withImports(side, bySide), network, seed).run()
