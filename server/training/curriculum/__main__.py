"""Train both sides up their curricula (doc/rl-review.md R6.6) before the league.

make curriculum CURRICULUM=warmup1                # Jack's stages, then the police's
make league LEAGUE=… CURRICULUM=warmup1           # runs it first, then starts both mains from it
uv run --group train python -m training.curriculum --help
"""

import argparse

from rl.networks import NETS, NetworkSpec
from rl.side import Side
from training.curriculum.curriculum import Curriculum
from training.curriculum.stages import STAGES


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="its folder: training/curricula/<name>/")
    p.add_argument(
        "--side",
        choices=[s.value for s in STAGES] + ["both"],
        default="both",
        help="whose curriculum (both: Jack's, then the police's)",
    )
    p.add_argument("--envs", type=int, default=7)
    p.add_argument("--net", choices=NETS, default=NetworkSpec.net, help="the new network's kind")
    p.add_argument("--hidden", type=int, default=NetworkSpec.hidden, help="the new network's width")
    p.add_argument("--layers", type=int, default=NetworkSpec.layers, help="the new network's message-passing layers")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    sides = list(STAGES) if args.side == "both" else [Side(args.side)]
    for side in sides:
        Curriculum(
            args.name,
            side,
            STAGES[side],
            args.envs,
            NetworkSpec(args.net, args.hidden, args.layers),
            args.seed,
            log=lambda line: print(line, flush=True),
        ).run()


if __name__ == "__main__":
    main()
