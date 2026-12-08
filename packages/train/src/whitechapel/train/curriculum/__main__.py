"""The warm-up (doc/rl-review.md R6.6): per side, a new network copies the
side's sensible bot, or the side's import (an earlier league's best main), before
the league. The other side's imports join the bots it plays against.

`make league` and `make warmup` make the warm-up packages/train/config/league.toml names; this
command makes one by hand:

    uv run --all-packages python -m whitechapel.train.curriculum --game whitechapel \\
        --name warmup1    # both sides: Jack's network, then the police's
    uv run --all-packages python -m whitechapel.train.curriculum --game whitechapel \\
        --name w2 --side police --layers 3 --hidden 64 \\
        --imports training/leagues/fast1/deploy/jack.pt training/leagues/fast1/deploy/police.pt
"""

import argparse

from whitechapel.train.console import logToConsole
from whitechapel.train.curriculum.warm_up import warmUp
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.network_arguments import addNetworkArguments, networkSpecOf


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    first, second = game.sides
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument("--name", required=True, help="its folder: training/curricula/<name>/")
    p.add_argument(
        "--side",
        choices=[s.value for s in game.sides] + ["both"],
        default="both",
        help=f"whose network (both: {first.value}'s, then {second.value}'s)",
    )
    addNetworkArguments(p, "the new network's")
    p.add_argument(
        "--imports",
        nargs="*",
        default=[],
        help="checkpoints (at most one per side): a side's import is its teacher instead of the bot, "
        "and the other side's imports join the opponents",
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    sides = list(game.sides) if args.side == "both" else [game.side(args.side)]
    warmUp(game, args.name, {side: networkSpecOf(args) for side in sides}, args.imports, args.seed)


if __name__ == "__main__":
    main()
