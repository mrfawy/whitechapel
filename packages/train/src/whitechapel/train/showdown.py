"""Leagues' deployment picks against each other (doc/selectors.md, "Showdown";
doc/rl-review.md R3): a selector of evaluations only.

For every league's pick of the game's first side (Whitechapel: Jack), one
trainer run (train.run) that trains nothing (a budget of 0) and evaluates the
pick on whole games against every league's pick of the second side (the
police), even weights; the table gives the first side's win rate against each,
from the run's record of each eval opponent. Every row's run has the same seed,
so each row starts on the same games. Read it by column: against the same
second side, the better first side wins more; by row: against the same first
side, the better second side lets it win less. Under the table, each side's
strongest pick on average over the other side's, and whether it is clearly the
strongest. The picks come from `make remote-best` (training/leagues/<league>/deploy/).
`make showdown` plays the leagues packages/train/config/showdown.toml names; its
folder, training/showdowns/<leagues>/, holds the runs and report.txt.
"""

import argparse
from collections.abc import Sequence

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train import parallel_runs, paths, train
from whitechapel.train.estimate import Estimate
from whitechapel.train.evaluation import Evaluation
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.ppo_schedule import PPOSchedule
from whitechapel.train.run_job import RunJob
from whitechapel.train.showdown_config import ShowdownConfig
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.trainer import Trainer
from whitechapel.train.weighted_opponent import WeightedOpponent
from whitechapel.train.win_record import WinRecord

LABEL = "showdown"  # the start of every row's run's label
FEWEST_TO_COMPARE = 2  # leagues, for a verdict


def pick(league: str, side: Side) -> str:
    """The league's deployment pick for the side (training/leagues/<league>/deploy/<side>.pt)."""
    path = paths.LEAGUES / league / "deploy" / f"{side.value}.pt"
    if not path.exists():
        raise FileNotFoundError(f"no {path}: run make remote-best (or make league-best) for league {league} first")
    return str(path)


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(parser)
    addOptions(parser, ShowdownConfig)
    args = parseWithConfig(parser, argv)
    if not args.leagues:
        parser.error("no leagues: name them in packages/train/config/showdown.toml (leagues = [...]) or with --leagues")
    return args


def rowRun(game: Game, config: ShowdownConfig, league: str, columns: Sequence[str]) -> TrainConfig:
    """The league's first side's row: an evaluation of its pick, on whole games,
    against every column's pick of the second side, evenly; no training."""
    opponents = tuple(WeightedOpponent(spec) for spec in columns)
    return TrainConfig(
        side=game.sides[0],
        runLabel=f"{LABEL}-{league}",
        trainingOpponents=opponents,  # none played: a budget of 0
        evalOpponents=opponents,
        episode=game.episodes[-1],
        evalGames=config.games * len(columns),
        seed=config.seed,
        start=pick(league, game.sides[0]),
        schedule=PPOSchedule(budget=0, evalEvery=0, patience=0),
        envs=config.envs,
    )


def showdown(game: Game, config: ShowdownConfig, trainer: Trainer[TrainRequest] = train.run) -> str:
    """The table of every league's first side against every league's second,
    each row printed as soon as its run ends, and each side's verdict; saved
    as report.txt in the showdown's folder."""
    folder = paths.SHOWDOWNS / config.name
    columns = [pick(league, game.sides[1]) for league in config.leagues]
    jobs = [RunJob(rowRun(game, config, league, columns), folder / "runs") for league in config.leagues]
    lines = headerLines(game, config)
    print("\n".join(lines), flush=True)
    rows: dict[str, list[WinRecord]] = {}
    for job, result in parallel_runs.trainJobs(game, jobs, 1, trainer):
        league = job.config.runLabel.removeprefix(f"{LABEL}-")
        rows[league] = cellsOf(result.evaluations[-1], columns)
        lines.append(rowLine(game, config, league, rows[league]))
        print(lines[-1], flush=True)
    verdicts = verdictLines(game, rows)
    print("\n".join(verdicts), flush=True)
    report = "\n".join([*lines, "", *verdicts])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.txt").write_text(report + "\n")
    return report


def cellsOf(evaluation: Evaluation, columns: Sequence[str]) -> list[WinRecord]:
    """The row's record against each column's pick, from its evaluation's, by the opponent's label."""
    return [evaluation.opponents[WeightedOpponent(spec).label] for spec in columns]


def width(config: ShowdownConfig) -> int:
    return max(len(name) for name in config.leagues) + 14


def headerLines(game: Game, config: ShowdownConfig) -> list[str]:
    first, second = game.sides
    return [
        f"{first.value}'s win rate (± two standard errors), about {config.games} games per pair "
        f"(a row's {config.games * len(config.leagues)} games, each against a {second.value} drawn evenly); "
        f"rows: whose {first.value}, columns: whose {second.value}",
        " " * width(config) + "".join(f"{name + ' ' + second.value:>{width(config)}}" for name in config.leagues),
    ]


def rowLine(game: Game, config: ShowdownConfig, league: str, cells: list[WinRecord]) -> str:
    estimates = [cell.estimate() for cell in cells]
    row = f"{league + ' ' + game.sides[0].value:<{width(config)}}"
    return row + "".join(f"{f'{e.value:.0%} ± {e.margin:.0%}':>{width(config)}}" for e in estimates)


def verdictLines(game: Game, rows: dict[str, list[WinRecord]]) -> list[str]:
    """Each side's strongest pick on average over the other side's picks: the
    first side's by its mean win rate along its row, the second side's by the
    first side's mean along its column (the lower, the stronger)."""
    first, second = game.sides
    leagues = list(rows)
    rowMeans = {league: Estimate.mean([cell.estimate() for cell in rows[league]]) for league in leagues}
    columnMeans = {league: columnStrength(rows, k) for k, league in enumerate(leagues)}
    return [verdictLine(first, rowMeans), verdictLine(second, columnMeans), *LEGEND]


def columnStrength(rows: dict[str, list[WinRecord]], column: int) -> Estimate:
    """The second side's strength in a column: 1 - the first side's mean win rate there."""
    mean = Estimate.mean([cells[column].estimate() for cells in rows.values()])
    return Estimate(1 - mean.value, mean.variance)


def verdictLine(side: Side, strengths: dict[str, Estimate]) -> str:
    """The side's strongest pick, and whether it is clearly the strongest or level with others."""
    if len(strengths) < FEWEST_TO_COMPARE:
        return f"{side.value}: one league, nothing to compare"
    best = max(strengths, key=lambda league: strengths[league].value)
    level = [league for league in strengths if league != best and not strengths[best].clearlyAbove(strengths[league])]
    verdict = f"level with {', '.join(level)}" if level else "clearly the strongest"
    mean = f"{strengths[best].value:.0%} ± {strengths[best].margin:.0%}"
    return f"{side.value}: {best}'s pick the strongest on average ({mean}), {verdict}"


LEGEND = [
    "the strongest on average: the first side's pick by its mean win rate along its row, the second side's by "
    "its mean down its column of 1 - the first side's win rate; clearly: beyond two standard errors of each "
    "difference, level: within them",
]


def main(argv: list[str] | None = None) -> None:
    game = gameOf(argv, __doc__)
    args = parseArgs(argv)
    try:
        config = ShowdownConfig(**optionsOf(ShowdownConfig, args))
        showdown(game, config)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e)) from e
    print(f"saved in {paths.SHOWDOWNS / config.name / 'report.txt'}")


if __name__ == "__main__":
    main()
