from dataclasses import dataclass

from thoth.core.option import option

GAMES = 200  # a seat's games: a rate to about ±7 points, a few minutes against a solver


@dataclass(frozen=True)
class OracleSettings:
    """How an agent is measured against the oracles."""

    games: int = option(default=GAMES, helpText="games in each seat the agent plays, and as many for perfect play's")
