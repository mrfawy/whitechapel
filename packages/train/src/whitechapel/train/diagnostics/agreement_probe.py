"""How often a network's likeliest move is a reference player's move (a
teacher, or a scripted bot), on the network's own positions
(doc/diagnostics.md): the network plays its population's seats in turn against
its opponents, sampling as in training; at each of its decisions the reference
is asked what it would do (a network reference: its likeliest move), and the
probe counts the agreements by the kind of the reference's move (the game's
Game.actionKind: Whitechapel's police move, search, arrest).

    python -m whitechapel.train.diagnostics.agreement_probe --game whitechapel --population player.police \\
        --network training/checkpoints/<run>/last.pt --reference <teacher> --opponents <jack spec> ... --games 20
"""

import argparse
import functools

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.game import Game
from whitechapel.train.diagnostics.agreement_counter import countAgreements
from whitechapel.train.diagnostics.agreement_job import AgreementJob
from whitechapel.train.diagnostics.agreement_result import AgreementResult
from whitechapel.train.diagnostics.probe_options import addProbeOptions, probeGamesOf
from whitechapel.train.game_option import gameOf
from whitechapel.train.win_record import WinRecord

GAMES = 20


class AgreementProbe:
    """Plays an AgreementJob's games and finds its AgreementResult."""

    def __init__(self, game: Game, job: AgreementJob):
        self.game, self.job = game, job

    def run(self, workers: int) -> AgreementResult:
        games = self.job.games
        played = games.played(functools.partial(countAgreements, self.game, self.job), workers)
        kinds: dict[str, WinRecord] = {}
        for game in played:
            for kind, record in game.items():
                kinds[kind] = kinds.get(kind, WinRecord(0, 0)) + record
        return AgreementResult(games.population.name, self.job.reference, games.games, kinds)


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addProbeOptions(parser, GAMES)
    parser.add_argument("--reference", required=True, help="the player compared with: a checkpoint or a bot's name")
    return parseWithConfig(parser, argv)


def main(argv: list[str] | None = None) -> None:
    game = gameOf(argv, __doc__)
    args = parseArgs(argv)
    try:
        result = AgreementProbe(game, AgreementJob(probeGamesOf(game, args), args.reference)).run(args.workers)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print(result.report())


if __name__ == "__main__":
    main()
