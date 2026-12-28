from dataclasses import dataclass

from thoth.core.game import Game
from thoth.train.league.league_train_request import LeagueTrainRequest
from thoth.train.league.models import Role
from thoth.train.run_job import RunJob


@dataclass(frozen=True)
class LeagueRunJob(RunJob):
    """A league learner's run: a RunJob, and what it is for (its run's record in
    the registry, the generation and the learner's role), and its opponents'
    player ids, in the order of the config's training opponents (its eval
    opponents too), so its last evaluation's games can be recorded."""

    responseId: int
    generation: int
    role: Role
    opponentIds: tuple[int, ...] = ()

    def request(self, game: Game) -> LeagueTrainRequest:
        return LeagueTrainRequest(
            game=game, config=self.config, checkpoints=self.checkpoints, generation=self.generation, role=self.role
        )

    @property
    def tag(self) -> str:
        return f"[g{self.generation} {self.config.side.value} {self.role.value}] "
