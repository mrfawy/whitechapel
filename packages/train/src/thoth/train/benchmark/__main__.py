"""A game's benchmark (`uv run benchmark --game <game> ...`, `make benchmark
ARGS="--game <game> ..."`), against its active pool: each population's
anchors (packages/train/config/benchmarks/<game>.toml) and the challengers of
its log's latest record (training/benchmarks/<game>/log.jsonl):

    benchmark --game <game> <agent> [<agent> ...] [--side <side>] [--fresh-seeds]
    benchmark --game <game> propose <agent> [<agent> ...] [--side <side>]
    benchmark --game <game> promote <agent> [<agent> ...] [--side <side>] [--source <label>]

An agent (a checkpoint, or a bot by name with --side) is measured against
its population's pool: its mean over the whole pool and over the anchors
alone, each with its noise, its worst member, each member's rate, the
members it trained against, and the log record its pool came from. A score
is kept beside its agent under the pool's fingerprint, so an agent is
measured once per pool; --fresh-seeds measures on other games, against the
same members.

`propose` is the showdown for the challenger slots, with the agents given
and the current challengers as candidates, and writes nothing; `promote` is
the same showdown, appended to the log when the slots change (--source: what
the candidates came from, a league's name).
"""

import argparse
from collections.abc import Callable

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import checkpointPath
from thoth.agents.spec import isCheckpoint
from thoth.core.config_options import addOptions
from thoth.core.game import Game
from thoth.core.game_registry import GAMES
from thoth.core.side import Side
from thoth.train.benchmark.benchmark_log import BenchmarkLog
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.pool_showdown import PoolShowdown
from thoth.train.benchmark.ruler_settings import RulerSettings
from thoth.train.benchmark.showdown import Showdown
from thoth.train.console import logToConsole

PROPOSE, PROMOTE = "propose", "promote"


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    args = commandParser().parse_args(argv)
    try:
        ruler = BenchmarkRuler.forGame(GAMES.load(args.game), args.workers)
        print(ACTIONS.get(args.agents[0], measured)(ruler, args))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def commandParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True, help="the game, by the name it registers")
    parser.add_argument(
        "agents", nargs="+", help=f"agents to measure (checkpoints or bots), or {PROPOSE} or {PROMOTE} and candidates"
    )
    parser.add_argument("--side", default=None, help="the side the agents play (a checkpoint's own unless set)")
    parser.add_argument("--fresh-seeds", action="store_true", help="on other games than the benchmark's own")
    parser.add_argument("--source", default=None, help=f"{PROMOTE}: what the candidates came from, in its record")
    addOptions(parser, RulerSettings)
    return parser


def measured(ruler: BenchmarkRuler, args: argparse.Namespace) -> str:
    lines = []
    for agent in args.agents:
        side = sideOf(ruler.game, agent, args.side)
        score = ruler.score(agent, side, fresh=args.fresh_seeds)
        seeds = " on fresh seeds" if args.fresh_seeds else ""
        lines.append(f"{agent} as {side.value}{seeds}: {score.line()}")
    return "\n".join(lines)


def proposed(ruler: BenchmarkRuler, args: argparse.Namespace) -> str:
    return "\n".join(showdownLines(showdownOf(ruler, args)))


def promoted(ruler: BenchmarkRuler, args: argparse.Namespace) -> str:
    showdowns = showdownOf(ruler, args)
    place = Showdown(ruler).promote(showdowns, args.source)
    log = BenchmarkLog(ruler.game.name).path
    outcome = "the slots are unchanged: nothing appended" if place is None else f"appended record {place} to {log}"
    return "\n".join([*showdownLines(showdowns), outcome])


def showdownOf(ruler: BenchmarkRuler, args: argparse.Namespace) -> tuple[PoolShowdown, ...]:
    """The showdown with the agents after the action as candidates."""
    action, *agents = args.agents
    if not agents:
        raise ValueError(f"{action} needs candidates: {action} <agent> [<agent> ...]")
    return Showdown(ruler).pools([(sideOf(ruler.game, agent, args.side), agent) for agent in agents])


def showdownLines(showdowns: tuple[PoolShowdown, ...]) -> list[str]:
    return [line for showdown in showdowns for line in showdown.lines()]


def sideOf(game: Game, agent: str, side: str | None) -> Side:
    """The side an agent plays: the one given, or a checkpoint's own."""
    if side is not None:
        return game.side(side)
    if not isCheckpoint(agent):
        raise ValueError(f"{agent} is a bot: say the side it plays with --side")
    return game.side(Checkpoint.load(checkpointPath(agent)).side)


ACTIONS: dict[str, Callable[[BenchmarkRuler, argparse.Namespace], str]] = {PROPOSE: proposed, PROMOTE: promoted}


if __name__ == "__main__":
    main()
