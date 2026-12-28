"""A game's benchmark (`uv run benchmark --game <game> ...`, `make benchmark
ARGS="--game <game> ..."`), against its latest version's mix: each
population's members, its anchors (research/<game>/benchmark.toml, version
0) and the agents each promotion added (a version each), weighted by how hard
each is for the rival population's best member, from the table of their
games; all of it in its database
(training/benchmarks/<game>/benchmark.sqlite):

    benchmark --game <game> <agent> [<agent> ...] [--side <side>]
    benchmark --game <game> propose <agent> [<agent> ...] [--side <side>]
    benchmark --game <game> promote <agent> [<agent> ...] [--side <side>] [--source <label>]
    benchmark --game <game> ratings

An agent (a checkpoint, or a bot by name) is measured against its rival
population's mix: its win rate with its noise, the bar it beats the mix past,
its worst member, each member's rate and weight, the members it trained
against, and the version of its mix. An agent is measured once per version,
its measurement and its games kept in the database.

A checkpoint plays its own side, and a bot the side of the one population
that has a bot of its name; --side says which when both have one.

`propose` says which candidates beat the mix and would join; `promote` joins
them in a new version: each plays every rival member and its mixes are
solved (--source: what the candidates came from). `ratings` prints every
agent of the table's rating, fitted from all its games, best first; it plays
nothing. Before measuring or promoting, the version's missing matches are
played and its mix solved (a new benchmark's anchors' among them).
"""

import argparse
from collections.abc import Callable, Sequence

from thoth.agents.agent_side import agentSide
from thoth.core.config_options import addOptions
from thoth.core.game_registry import GAMES
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.promoter import Promoter
from thoth.train.benchmark.ratings import Ratings
from thoth.train.benchmark.ruler_settings import RulerSettings
from thoth.train.console import logToConsole

PROPOSE, PROMOTE, RATINGS = "propose", "promote", "ratings"


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    args = commandParser().parse_args(argv)
    try:
        game = GAMES.load(args.game)
        with BenchmarkStore(Benchmark.load(game)) as store:
            print(answer(BenchmarkRuler(game, store, args.workers), args))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def commandParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True, help="the game, by the name it registers")
    parser.add_argument(
        "agents",
        nargs="+",
        help=f"agents to measure (checkpoints or bots), {PROPOSE} or {PROMOTE} and candidates, or {RATINGS}",
    )
    parser.add_argument("--side", default=None, help="the side of a bot both populations have one of by its name")
    parser.add_argument("--source", default=None, help=f"{PROMOTE}: what the candidates came from, in its record")
    addOptions(parser, RulerSettings)
    return parser


def answer(ruler: BenchmarkRuler, args: argparse.Namespace) -> str:
    """What the action asks, the version completed first (ratings: as the table is)."""
    if args.agents == [RATINGS]:
        return "\n".join(Ratings.of(ruler.game, ruler.store).lines())
    ruler.completeVersion()
    return ACTIONS.get(args.agents[0], measured)(ruler, args)


def measured(ruler: BenchmarkRuler, args: argparse.Namespace) -> str:
    lines = []
    for agent in args.agents:
        side = agentSide(ruler.game, agent, args.side)
        lines.append(f"{agent} as {side.value}: {ruler.score(agent, side).line()}")
    return "\n".join(lines)


def proposed(ruler: BenchmarkRuler, args: argparse.Namespace) -> str:
    return "\n".join(candidateLines(candidatesOf(ruler, args)))


def promoted(ruler: BenchmarkRuler, args: argparse.Namespace) -> str:
    candidates = candidatesOf(ruler, args)
    version = Promoter(ruler).promote(candidates, args.source)
    outcome = "none beats the mix: no new version" if version is None else f"version {version}, in {store(ruler)}"
    return "\n".join([*candidateLines(candidates), outcome])


def store(ruler: BenchmarkRuler) -> str:
    return str(BenchmarkStore.path(ruler.game.name))


def candidatesOf(ruler: BenchmarkRuler, args: argparse.Namespace) -> tuple[BenchmarkScore, ...]:
    """The candidates after the action, scored against the mix."""
    action, *agents = args.agents
    if not agents:
        raise ValueError(f"{action} needs candidates: {action} <agent> [<agent> ...]")
    return Promoter(ruler).candidates([(agentSide(ruler.game, agent, args.side), agent) for agent in agents])


def candidateLines(candidates: Sequence[BenchmarkScore]) -> list[str]:
    return [f"{'joins' if s.beatsTheMix() else 'stays out'}: {s.agent} as {s.side}: {s.line()}" for s in candidates]


ACTIONS: dict[str, Callable[[BenchmarkRuler, argparse.Namespace], str]] = {PROPOSE: proposed, PROMOTE: promoted}


if __name__ == "__main__":
    main()
