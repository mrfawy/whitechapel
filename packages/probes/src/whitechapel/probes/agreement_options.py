from dataclasses import dataclass

from whitechapel.core.option import option

# every game has a random bot for each side: its agreement is what chance gives, the baseline
DEFAULT_PLAYERS = ("random",)


@dataclass(frozen=True)
class AgreementOptions:
    """The `agreement` probe's settings."""

    players: list[str] = option(
        factory=lambda: list(DEFAULT_PLAYERS),
        helpText="the players compared with the learner, for its side: bots by name, checkpoints by path",
    )

    def __post_init__(self):
        if not self.players:
            raise ValueError("the agreement probe compares the learner with one player or more")
