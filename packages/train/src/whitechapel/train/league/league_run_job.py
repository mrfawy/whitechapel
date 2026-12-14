from dataclasses import dataclass

from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.train.league.league_train_request import LeagueTrainRequest
from whitechapel.train.league.models import Role
from whitechapel.train.run_job import RunJob


@dataclass(frozen=True)
class LeagueRunJob(RunJob):
    """A league learner's run: a RunJob, and what it is for (its run's record in
    the registry, the generation and the learner's role)."""

    responseId: int
    generation: int
    role: Role

    def request(self, game: Game, opponent: Policy) -> LeagueTrainRequest:
        return LeagueTrainRequest(
            game=game,
            config=self.config,
            opponent=opponent,
            runPrefix=self.runPrefix,
            checkpoints=self.checkpoints,
            generation=self.generation,
            role=self.role,
        )

    @property
    def tag(self) -> str:
        return f"[g{self.generation} {self.config.side.value} {self.role.value}] "
