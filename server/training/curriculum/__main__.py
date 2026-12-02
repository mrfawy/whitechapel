"""The warm-up (doc/rl-review.md R6.6): per side, a new network copies the
side's sensible bot, before the league.

make curriculum CURRICULUM=warmup1                # Jack's network, then the police's
make league LEAGUE=… CURRICULUM=warmup1           # makes it first, then starts both mains from it
uv run --group train python -m training.curriculum --help
"""

import argparse

from rl.side import Side
from training.console import logToConsole
from training.curriculum.curriculum import Curriculum
from training.curriculum.stages import WARM_UP
from training.network_arguments import addNetworkArguments, networkSpecOf


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="its folder: training/curricula/<name>/")
    p.add_argument(
        "--side",
        choices=[s.value for s in Side] + ["both"],
        default="both",
        help="whose network (both: Jack's, then the police's)",
    )
    addNetworkArguments(p, "the new network's")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    sides = list(Side) if args.side == "both" else [Side(args.side)]
    for side in sides:
        Curriculum(args.name, side, WARM_UP[side], networkSpecOf(args), args.seed).run()


if __name__ == "__main__":
    main()
