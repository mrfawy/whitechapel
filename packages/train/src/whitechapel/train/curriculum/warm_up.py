from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.game import Game
from whitechapel.core.population import Population
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.stages import warmUpStage
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.population_roles import PopulationRoles


def warmUp(
    game: Game,
    name: str,
    networks: dict[Population, NetworkSpec],
    roles: dict[str, PopulationRoles],
    seed: int = 0,
) -> None:
    """Warm-up `name` (doc/rl-review.md R6.6) for each population in `networks`,
    in their order: a new network of that shape copies the population's teacher,
    against its opponents' pool. A population done before is kept."""
    for curriculum in curricula(game, name, networks, roles, seed):
        curriculum.run()


def curricula(
    game: Game,
    name: str,
    networks: dict[Population, NetworkSpec],
    roles: dict[str, PopulationRoles],
    seed: int = 0,
) -> list[Curriculum]:
    """Warm-up `name` of each population in `networks`, in their order: to run
    whole (`warmUp`), or a round at a time and then finished (the research loop)."""
    return [
        Curriculum(game, name, ImitationTask(warmUpStage(game, players, roles), players, network, seed))
        for players, network in networks.items()
    ]
