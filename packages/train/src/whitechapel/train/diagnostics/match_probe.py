"""The match probe (doc/diagnostics.md): does a change help? Two players of a
population (a candidate and an incumbent: checkpoints or bot names) play the
same games against the same opponents until the signal is clear, with a cap:
the paired rule the league judges its generations and runs by.

    uv run --all-packages python -m whitechapel.train.diagnostics.match_probe --game whitechapel \\
        --population player.police --candidate new.pt --incumbent old.pt --opponents evasive jack.pt
"""

import argparse

from whitechapel.core.population import population
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.matches.matchup import Matchup
from whitechapel.train.matches.paired_rule import PairedRule
from whitechapel.train.matches.paired_test import PairedTest


def main(argv: list[str] | None = None) -> None:
    game = gameOf(argv, __doc__)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument("--population", required=True, help="whose players: e.g. player.police, or player")
    p.add_argument("--candidate", required=True, help="the player that may be better")
    p.add_argument("--incumbent", required=True, help="the player it is compared with")
    p.add_argument("--opponents", nargs="+", required=True, help="the opponents both play: bot names or checkpoints")
    p.add_argument("--weights", nargs="+", type=float, default=None, help="each opponent's share (evenly if none)")
    p.add_argument("--batch", type=int, default=PairedRule.batch, help="games each a batch")
    p.add_argument("--margin", type=float, default=PairedRule.margin, help="level once the noise is below this")
    p.add_argument("--max-pairs", type=int, default=PairedRule.cap, help="the most games each")
    p.add_argument("--workers", type=int, default=PairedTest.workers, help="worker processes")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    weights = tuple(args.weights) if args.weights is not None else (1.0,) * len(args.opponents)
    try:
        matchup = Matchup(
            population(game, args.population), args.candidate, args.incumbent, tuple(args.opponents), weights, args.seed
        )
        test = PairedTest(PairedRule(args.batch, args.margin, args.max_pairs), args.workers)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print(test.run(game, matchup).line())


if __name__ == "__main__":
    main()
