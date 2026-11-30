"""Train a side up its curriculum (doc/rl-review.md R6.6) before the league.

    make curriculum CURRICULUM=jack1                       # Jack's stages
    make league LEAGUE=… LEAGUE_ARGS="--start-jack training/curricula/jack1/jack.pt"
    uv run --group train python -m training.curriculum --help
"""

import argparse

from rl.side import Side
from training.curriculum.curriculum import Curriculum
from training.curriculum.stages import STAGES


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="its folder: training/curricula/<name>/")
    p.add_argument("--side", choices=[s.value for s in STAGES], default="jack")
    p.add_argument("--envs", type=int, default=7)
    p.add_argument("--hidden", type=int, default=64, help="the new network's GNN width")
    p.add_argument("--layers", type=int, default=3, help="the new network's message-passing layers")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    side = Side(args.side)
    Curriculum(args.name, side, STAGES[side], args.envs, args.hidden, args.layers, args.seed,
               log=lambda line: print(line, flush=True)).run()


if __name__ == "__main__":
    main()
