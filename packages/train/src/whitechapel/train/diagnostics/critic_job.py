from dataclasses import dataclass

from whitechapel.train.diagnostics.probe_games import ProbeGames


@dataclass(frozen=True)
class CriticJob:
    """A critic probe (critic_probe.py): the games its network plays (a
    checkpoint), and the epochs a fresh critic trains for each return target."""

    games: ProbeGames
    epochs: int
