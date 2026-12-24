from dataclasses import dataclass, field

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.game import Game
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.start_checkpoint import startCheckpoint
from whitechapel.train.train_config import TrainConfig


@dataclass(frozen=True)
class ImitationTask:
    """A network copies a teacher: the stage (whom it copies, against whom, how
    much), the side it plays, its shape, the seed of the teacher's recorded
    games and of its training, the settings of its auxiliary heads' loss
    (counted only when its shape has heads), the rewards its recorded returns
    follow (None: the game's), the checkpoint it starts from (None: a new
    network of its shape), and the worker processes its recordings play in."""

    stage: ImitationStage
    side: Side
    network: NetworkSpec
    seed: int
    auxiliary: AuxiliaryConfig = field(default_factory=AuxiliaryConfig)  # for a network with heads
    rewards: RewardSettings | None = None
    start: str | None = None
    workers: int = 1

    @classmethod
    def of(cls, game: Game, config: TrainConfig) -> "ImitationTask":
        """An imitate run's task: its side's teacher and rounds ([<side>.imitate]),
        its training opponents, and as many decisions a round as the game says
        (`Game.warmUp`)."""
        teacher = config.imitate.teacher
        if teacher is None:
            raise ValueError(f"an imitate run copies a teacher: set teacher in the [{config.side.value}.imitate] table")
        recording = game.warmUp(config.side)
        stage = ImitationStage(
            ImitationStage.nameOf(teacher),
            teacher,
            tuple(opponent.spec for opponent in config.trainingOpponents),
            recording.decisions,
            keep=recording.keep,
            maxRounds=config.imitate.maxRounds,
        )
        start = startCheckpoint(config)
        network = start.network if start is not None else config.network or NetworkSpec()
        return cls(
            stage, config.side, network, config.seed, config.auxiliary, config.rewards, config.start, config.envs
        )

    @property
    def recording(self) -> tuple[ImitationStage, Side, int, RewardSettings | None]:
        """What decides the teacher's recording: tasks alike in it can share one."""
        return self.stage, self.side, self.seed, self.rewards
