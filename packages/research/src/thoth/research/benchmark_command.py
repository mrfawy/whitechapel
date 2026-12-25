"""A game's benchmark, the version its study's harness names (`uv run
benchmark --game <game> ...`, `make benchmark ARGS="--game <game> ..."`):

    benchmark --game <game> <agent> [<agent> ...] [--baseline <agent>] [--side <side>] [--fresh-seeds]
    benchmark --game <game> propose
    benchmark --game <game> promote --add <agent> [<agent> ...] [--retire <member> ...]

An agent (a checkpoint, or a bot by name with --side) is measured against its
side's pool: its mean with its noise, its worst member, each member's rate
and the members it trained against; with a baseline, each one's difference
from it with that difference's noise. A score is kept beside its agent, so
an agent is measured once per version; --fresh-seeds measures on other
games, against the same members.

`propose` applies the harness's rules to the study's log (a promotion is
due when a population's kept best scores above the harness's level) and
writes nothing; `promote` is a person's approval: it writes the next version
and measures each population's kept best on it.
"""

import argparse
import logging
from collections.abc import Callable

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import checkpointPath
from thoth.agents.spec import isCheckpoint
from thoth.core.config_options import addOptions
from thoth.core.game import Game
from thoth.core.game_registry import GAMES
from thoth.core.seats import populations
from thoth.core.side import Side
from thoth.research import paths
from thoth.research.harness import Harness
from thoth.research.outer_loop import OuterLoop
from thoth.research.runner_settings import RunnerSettings
from thoth.research.study import Study
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import percent, points
from thoth.train.console import logToConsole

PROPOSE, PROMOTE = "propose", "promote"


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    logging.getLogger("thoth.research").setLevel(logging.INFO)
    args = commandParser().parse_args(argv)
    try:
        print(actionOf(args)(args))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def commandParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True, help="the game, by the name it registers")
    parser.add_argument(
        "agents", nargs="+", help=f"agents to measure (checkpoints or bots), or {PROPOSE}, or {PROMOTE}"
    )
    parser.add_argument("--baseline", default=None, help="an agent each one's difference is measured from")
    parser.add_argument("--side", default=None, help="the side the agents play (a checkpoint's own unless set)")
    parser.add_argument("--fresh-seeds", action="store_true", help="on other games than the benchmark's own")
    parser.add_argument("--add", nargs="+", default=[], help=f"{PROMOTE}: the agents the next version adds")
    parser.add_argument("--retire", nargs="*", default=[], help=f"{PROMOTE}: the members it retires")
    addOptions(parser, RunnerSettings)
    return parser


def actionOf(args: argparse.Namespace) -> Callable[[argparse.Namespace], str]:
    """What the command does: propose, promote, or measure its agents."""
    return {(PROPOSE,): proposed, (PROMOTE,): promoted}.get(tuple(args.agents), measured)


def measured(args: argparse.Namespace) -> str:
    game = GAMES.load(args.game)
    ruler = BenchmarkRuler(game, Benchmark.load(game, Harness.forGame(args.game).benchmark), args.workers)
    baseline = None if args.baseline is None else ruler.score(args.baseline, sideOf(game, args.baseline, args.side))
    lines = []
    for agent in args.agents:
        side = sideOf(game, agent, args.side)
        score = ruler.score(agent, side, fresh=args.fresh_seeds)
        seeds = " on fresh seeds" if args.fresh_seeds else ""
        lines.append(f"{agent} as {side.value} on v{ruler.benchmark.version}{seeds}: {score.line()}")
        if baseline is not None:
            lines.append(f"  {points(score.estimate().minus(baseline.estimate()))} from {args.baseline}")
    return "\n".join(lines)


def sideOf(game: Game, agent: str, side: str | None) -> Side:
    """The side an agent plays: the one given, or a checkpoint's own."""
    if side is not None:
        return game.side(side)
    if not isCheckpoint(agent):
        raise ValueError(f"{agent} is a bot: say the side it plays with --side")
    return game.side(Checkpoint.load(checkpointPath(agent)).side)


def proposed(args: argparse.Namespace) -> str:
    with Study.open(args.game) as study:
        return OuterLoop(study, study.setup.ruler(args.workers)).proposal().text()


def promoted(args: argparse.Namespace) -> str:
    if not args.add:
        raise ValueError(f"{PROMOTE} adds agents: --add <agent> [<agent> ...]")
    with Study.open(args.game) as study:
        setup = study.setup
        promotion = setup.benchmark.promoted(setup.game, args.add, args.retire)
        retired = f"; retired {', '.join(args.retire)}" if args.retire else ""
        path = promotion.write(f"Promoted from v{setup.benchmark.version}: added {', '.join(args.add)}{retired}.")
        ruler = BenchmarkRuler(setup.game, promotion, args.workers)
        lines = [f"wrote {path}"]
        for side in populations(setup.game):
            best = study.log.keptBest(side.value)
            if best is not None:
                lines.append(
                    f"{side.value}'s kept best, {best.agent}: {percent(ruler.score(best.agent, side).estimate())}"
                )
        harness = paths.HARNESSES / f"{args.game}.toml"
        lines.append(
            f"the study measures on it once its harness names it: benchmark = {promotion.version} in {harness}"
        )
        return "\n".join(lines)


if __name__ == "__main__":
    main()
