"""A study's report (`make study-report ARGS="--game <game>"`): its progress
as the queue and the benchmark keep it, written to
training/research/<game>/report/ (summary.txt, and <side>_progress.png per
population) and printed. Every done job's agents, numbered in the order
their jobs ended, with their ratings and their scores against the latest
version's mix; each population's best agent, its network and how it was
trained, a step a job from the baseline; the budgets; what failed, runs and
waits; the promotions; each done job's config as it ran; and per population
a plot of the ratings by job number, with the latest mix below. It
reads and measures nothing: an agent shows its score once the benchmark has
measured it (`make benchmark ARGS="--game <game> <agent>"`)."""

import argparse

from thoth.agents.paths import portable
from thoth.research.study import Study
from thoth.research.study_report import StudyReport


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True, help="the study's game, by the name it registers")
    args = parser.parse_args(argv)
    try:
        with Study.open(args.game) as study:
            report = StudyReport.of(study)
            written = report.write()
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print(report.text(), end="")
    print(f"\nwritten: {', '.join(portable(path) for path in written)}")


if __name__ == "__main__":
    main()
