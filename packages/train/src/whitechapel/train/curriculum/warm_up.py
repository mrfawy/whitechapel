from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.stages import warmUpStage
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.side_roles import SideRoles


def warmUp(
    game: Game, name: str, networks: dict[Side, NetworkSpec], roles: dict[str, SideRoles], seed: int = 0
) -> None:
    """Warm-up `name` (doc/rl-review.md R6.6) for each side in `networks`, in
    their order: a new network of that shape copies the side's teacher, against
    the other side's pool. A side done before is kept."""
    for side, network in networks.items():
        Curriculum(game, name, ImitationTask(warmUpStage(game, side, roles), side, network, seed)).run()
