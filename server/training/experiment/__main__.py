"""Run an experiment (training/experiment/): `make experiment` runs the one
config/experiment.toml describes, `make experiment-report` prints its table.
It resumes where it stopped.

    uv run --group train python -m training.experiment --config config/experiment.toml
    uv run --group train python -m training.experiment --config config/experiment.toml --report
"""

import argparse

from cli.config_arguments import parseWithConfig
from rl.networks import NetworkSpec
from rl.side import Side
from training import paths
from training.console import logToConsole, logToFile
from training.experiment.experiment import Experiment
from training.experiment.experiment_config import ExperimentConfig


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    args = parseArgs(argv)
    try:
        experiment = Experiment(configOf(args))
        if args.report:
            print(experiment.writeReport())
            return
        with logToFile(paths.EXPERIMENTS / args.name / "experiment.log"):
            experiment.run()
    except ValueError as e:
        raise SystemExit(str(e)) from e


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    d = ExperimentConfig
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="its folder: training/experiments/<name>/")
    p.add_argument("--side", choices=[s.value for s in Side], required=True, help="whose networks")
    p.add_argument("--networks", nargs="+", required=True, help="the shapes compared, e.g. gnn2x64 gnn2x32h128")
    p.add_argument("--opponent", required=True, help="what every run trains against: a bot or a checkpoint .pt")
    p.add_argument("--yardsticks", nargs="+", required=True, help="what every run's last checkpoint is measured against")
    p.add_argument("--imports", nargs="*", default=[], help="the copies' teacher (the side's import) and extra opponents")
    p.add_argument("--seeds", nargs="+", type=int, default=list(d.seeds), help="each network's runs")
    p.add_argument("--yardstick-games", type=int, default=d.yardstickGames, help="games against each yardstick")
    p.add_argument("--decisions", type=int, default=d.decisions, help="a run's budget, in decisions")
    p.add_argument("--epoch", type=int, default=d.epoch, help="decisions between a run's evaluations")
    p.add_argument("--eval-episodes", type=int, default=d.evalEpisodes, help="games per evaluation")
    p.add_argument("--envs", type=int, default=d.envs, help="worker processes")
    p.add_argument("--learning-rate", type=float, default=d.learningRate, help="PPO's step size")
    p.add_argument("--report", action="store_true", help="print the table of the runs so far, and run nothing")
    return parseWithConfig(p, argv)


def configOf(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        name=args.name,
        side=Side(args.side),
        networks=tuple(NetworkSpec.parse(name) for name in args.networks),
        opponent=args.opponent,
        yardsticks=tuple(args.yardsticks),
        imports=tuple(args.imports),
        seeds=tuple(args.seeds),
        yardstickGames=args.yardstick_games,
        decisions=args.decisions,
        epoch=args.epoch,
        evalEpisodes=args.eval_episodes,
        envs=args.envs,
        learningRate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
