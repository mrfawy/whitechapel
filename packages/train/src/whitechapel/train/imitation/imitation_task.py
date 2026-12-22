from dataclasses import dataclass

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.population import Population
from whitechapel.train.imitation.imitation_stage import ImitationStage


@dataclass(frozen=True)
class ImitationTask:
    """A new network copies a teacher: the stage (whom it copies, against
    whom, how much), the population it plays for, its shape, and the seed of the
    teacher's recorded games and of its training."""

    stage: ImitationStage
    population: Population
    network: NetworkSpec
    seed: int

    @property
    def recording(self) -> tuple[ImitationStage, Population, int]:
        """What decides the teacher's recording: tasks alike in it can share one."""
        return self.stage, self.population, self.seed
