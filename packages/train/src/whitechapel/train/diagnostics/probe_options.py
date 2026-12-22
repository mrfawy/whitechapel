"""The options every probe command shares (critic_probe.py, agreement_probe.py,
reward_breakdown.py): the game, the probed population and its player, its
opponents, the games, the workers and the seed."""

import argparse

from whitechapel.core.game import Game
from whitechapel.core.population import population
from whitechapel.train.diagnostics.probe_games import ProbeGames
from whitechapel.train.game_option import addGameOption


def addProbeOptions(parser: argparse.ArgumentParser, games: int) -> None:
    """The shared options, `games` the command's default number of games."""
    addGameOption(parser)
    parser.add_argument(
        "--population", required=True, help="the probed population, by its name (player.<seat>; player if symmetric)"
    )
    parser.add_argument(
        "--network",
        required=True,
        help="the probed player: a checkpoint (.pt), or a bot's name for a probe that needs no network",
    )
    parser.add_argument(
        "--opponents", nargs="+", required=True, help="its opponents: checkpoints or bots' names, one drawn per game"
    )
    parser.add_argument(
        "--weights", nargs="+", type=float, default=None, help="each opponent's weight (evenly if none)"
    )
    parser.add_argument("--games", type=int, default=games, help="games played, the population's seats in turn")
    parser.add_argument("--workers", type=int, default=1, help="games played at a time, in worker processes")
    parser.add_argument("--seed", type=int, default=0, help="the first game's seed; the same seed, the same probe")


def probeGamesOf(game: Game, args: argparse.Namespace) -> ProbeGames:
    """The games the parsed options name; ValueError for a population the game
    doesn't have, or weights that don't match the opponents."""
    weights = tuple(args.weights) if args.weights is not None else (1.0,) * len(args.opponents)
    return ProbeGames(
        population(game, args.population), args.network, tuple(args.opponents), weights, args.games, args.seed
    )
