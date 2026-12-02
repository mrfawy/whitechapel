"""Train both sides up their curricula (doc/rl-review.md R6.6) before the league.

make curriculum CURRICULUM=warmup1                # Jack's stages, then the police's
make league LEAGUE=… CURRICULUM=warmup1           # runs it first, then starts both mains from it
uv run --group train python -m training.curriculum --help
"""

import argparse

from rl.side import Side
from training.console import logToConsole
from training.curriculum.curriculum import Curriculum
from training.curriculum.stages import PLANS
from training.network_arguments import addNetworkArguments, networkSpecOf
from training.train_config import TrainConfig


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="its folder: training/curricula/<name>/")
    p.add_argument(
        "--plan",
        choices=list(PLANS),
        default="reinforcement",
        help="reinforcement: curricula of training runs against bots; imitation: a new network copies each side's "
        "sensible bot (evasive Jack, heuristic police)",
    )
    p.add_argument(
        "--side",
        choices=[s.value for s in Side] + ["both"],
        default="both",
        help="whose curriculum (both: Jack's, then the police's)",
    )
    p.add_argument("--envs", type=int, default=TrainConfig.envs, help="worker processes per run")
    addNetworkArguments(p, "the new network's")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    sides = list(Side) if args.side == "both" else [Side(args.side)]
    for side in sides:
        stages = PLANS[args.plan][side]
        Curriculum(args.name, side, stages, args.envs, networkSpecOf(args), args.seed, plan=args.plan).run()


if __name__ == "__main__":
    main()
