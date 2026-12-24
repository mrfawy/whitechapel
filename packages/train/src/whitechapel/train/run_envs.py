from dataclasses import dataclass

from whitechapel.core.game import Game
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.envs import EnvFactory, envFactory, tracedEnvFactory
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.train_config import TrainConfig


@dataclass(frozen=True)
class RunEnvs:
    """A training run's envs: its learner against its training opponents, and
    against its eval opponents, each a mix drawn from by weight once a game.
    `tests` are the learner's evaluations' envs: the eval opponents', their
    games traced when the run's telemetry is on (`evaluation` stays untraced,
    for the random learner's baseline). All are made from the run's config in
    the run's process."""

    training: EnvFactory
    evaluation: EnvFactory
    tests: EnvFactory

    @classmethod
    def of(cls, game: Game, config: TrainConfig, episode: str) -> "RunEnvs":
        """The run's envs, its opponents made from their specs (the training ones
        evaluated too when it names no eval opponents)."""
        side, settings = config.side, EnvSettings(episode, config.fixedSeed, config.rewards)
        training = PolicyMix.of(game, side.opponent, config.trainingOpponents)
        evaluation = PolicyMix.of(game, side.opponent, config.evalOpponents) if config.evalOpponents else training
        untraced = envFactory(game, side, evaluation, settings)
        specs = tuple(opponent.spec for opponent in config.evaluated)
        tests = tracedEnvFactory(game, side, evaluation, settings, specs) if config.telemetry else untraced
        return cls(envFactory(game, side, training, settings), untraced, tests)
