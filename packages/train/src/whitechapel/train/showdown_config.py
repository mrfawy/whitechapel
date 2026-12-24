from dataclasses import dataclass

from whitechapel.core.option import option
from whitechapel.train.train_config import TrainConfig

GAMES_PER_PAIR = 400


@dataclass(frozen=True)
class ShowdownConfig:
    """A showdown (train/showdown.py): the leagues whose deployment picks play
    each other, about how many games each pair plays, the seed of every row's
    evaluation, and its worker processes (a run's by default)."""

    leagues: tuple[str, ...] = option(
        default=(), helpText="leagues whose picks play (training/leagues/<league>/deploy/)"
    )
    games: int = option(default=GAMES_PER_PAIR, helpText="games per pair, about (a row's evaluation shares them)")
    seed: int = option(default=0, helpText="the seed of every row's evaluation: each row starts on the same games")
    envs: int = option(default=TrainConfig.envs, helpText="worker processes for each row's evaluation")

    def __post_init__(self):
        if not self.leagues:
            raise ValueError("a showdown needs leagues")
        if self.games < 1:
            raise ValueError(f"a showdown plays at least 1 game a pair, not {self.games}")

    @property
    def name(self) -> str:
        """Its folder's name, training/showdowns/<name>/: its leagues."""
        return "-".join(self.leagues)
