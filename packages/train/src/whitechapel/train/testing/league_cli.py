"""Stand-ins for what the league's command line starts, so a test checks what it
asked for (the config it read, the generations, the warm-up) without training."""

from collections.abc import Callable
from types import SimpleNamespace


def recordLeagueRuns(runs: list) -> Callable:
    """Stands in for League in the CLI: records (config, generations) instead of running."""

    def makeLeague(config, registry, game):
        def run(generations):
            runs.append((config, generations))

        return SimpleNamespace(run=run)

    return makeLeague


def recordWarmUps(warmUps: list) -> Callable:
    """Stands in for the warm-up in the CLI: records (name, networks, imports, seed)."""

    def warmUp(game, name, networks, imports, seed):
        warmUps.append((name, networks, imports, seed))

    return warmUp
