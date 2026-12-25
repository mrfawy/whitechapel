"""A runner of a study's jobs (`make runner ARGS="--game <game>"`; `make
remote-runner` on the training machine): it takes the queue's jobs, the
highest priority first, then the oldest, `--parallel` at a time, each in a
process of its own; judges each done job's agents by the keep rule and logs
them; follows with the outer loop (a league when a population stops
improving, a promotion's proposal); and ends once no job can start. Several
runners may share a queue."""

import argparse
import logging

from thoth.core.config_options import addOptions, optionsOf
from thoth.research.runner import Runner
from thoth.research.runner_settings import RunnerSettings
from thoth.research.study import Study
from thoth.train.console import logToConsole, logToFile

RUNNER_LOG = "runner.log"  # in a study's folder: its runners' lines


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    logging.getLogger("thoth.research").setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", required=True, help="the study's game, by the name it registers")
    addOptions(parser, RunnerSettings)
    args = parser.parse_args(argv)
    try:
        with Study.open(args.game) as study, logToFile(study.setup.folder / RUNNER_LOG):
            Runner(study, RunnerSettings(**optionsOf(RunnerSettings, args))).run()
    except ValueError as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    main()
