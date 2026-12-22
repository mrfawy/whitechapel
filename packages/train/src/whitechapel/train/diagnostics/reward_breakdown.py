"""What each reward term paid a population's player, in its won, drawn and lost
games apart (doc/diagnostics.md, "shaping"): the outcome, the game's event
rewards (Whitechapel's nights), and the shaping of each part of its potential
(TurnBasedEnv.potentialParts: Whitechapel's shapers, by their weights' names).
The player plays its population's seats in turn against its opponents; the
probe recomputes each part's shaping at the player's decisions as the env pays
it, and checks that the parts add up to the shaping paid. Shaping that is large
and the same in won and lost games drives learning more than the outcome does.

    python -m whitechapel.train.diagnostics.reward_breakdown --game whitechapel --population player.police \\
        --network training/checkpoints/<run>/last.pt --opponents <jack spec> ... --games 40
"""

import argparse
import functools

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.game import Game
from whitechapel.train.diagnostics.breakdown_result import BreakdownResult
from whitechapel.train.diagnostics.probe_games import ProbeGames
from whitechapel.train.diagnostics.probe_options import addProbeOptions, probeGamesOf
from whitechapel.train.diagnostics.reward_ledger import ledgerOf
from whitechapel.train.game_option import gameOf

GAMES = 40


class RewardBreakdown:
    """Plays a probe's games and finds its BreakdownResult."""

    def __init__(self, game: Game, games: ProbeGames):
        self.game, self.games = game, games

    def run(self, workers: int) -> BreakdownResult:
        played = self.games.played(functools.partial(ledgerOf, self.game, self.games.player), workers)
        return BreakdownResult(self.games.population.name, tuple(played))


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addProbeOptions(parser, GAMES)
    return parseWithConfig(parser, argv)


def main(argv: list[str] | None = None) -> None:
    game = gameOf(argv, __doc__)
    args = parseArgs(argv)
    try:
        result = RewardBreakdown(game, probeGamesOf(game, args)).run(args.workers)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print(result.report())


if __name__ == "__main__":
    main()
