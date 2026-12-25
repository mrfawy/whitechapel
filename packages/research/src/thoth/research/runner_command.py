"""A runner of a study's jobs (`make runner ARGS="--game <game>"`; `make
remote-runner` on the training machine): it takes the board's jobs in their
order, `--parallel` at a time, each in a process of its own under the
study's constraints; judges each done job's agents by the keep rule on the
benchmark and logs them; sends a done league's picks to the benchmark's
showdown; and ends once no job can start. Several runners may share a
queue; one that starts returns to waiting the jobs of a runner on this host
that is gone."""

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
