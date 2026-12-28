"""The game's own metric a league counts in its matches: its first after "win"."""

from thoth.core.game import Game
from thoth.core.metrics import WIN
from thoth.train.tally import Tally


def ownMetric(game: Game) -> str | None:
    """The game's own metric a match counts the hits of: its first after "win"; None if it has none."""
    return next((m for m in game.metrics if m != WIN), None)


def metricHits(game: Game, tally: Tally) -> int:
    """The games of `tally` that met the game's own metric (0 if it has none: the registry keeps one count)."""
    metric = ownMetric(game)
    return tally.hits.get(metric, 0) if metric is not None else 0
