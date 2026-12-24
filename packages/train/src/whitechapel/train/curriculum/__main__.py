"""The warm-up (doc/rl-review.md R6.6): per side, a new network copies the
side's teacher (a scripted policy, or an earlier league's best main) before the
league, from the teacher's games against the other side's pool: an imitate
run (train/curriculum/stages.py) whose last network is the league's base.

`make league` and `make warmup` make the warm-up packages/train/config/league.toml names; this
command makes one by hand:

    uv run --all-packages python -m whitechapel.train.curriculum --game whitechapel \\
        --name w2 --side police --actor-layers 3 --actor-hidden 64 \\
        --police-imitate-teacher training/leagues/fast1/deploy/police.pt \\
        --jack-pool evasive shortest_path wander training/leagues/fast1/deploy/jack.pt
"""

import argparse

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.train.console import logToConsole
from whitechapel.train.curriculum.warm_up import warmUp
from whitechapel.train.curriculum.warm_up_side import WarmUpSide
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.network_options import addNetworkOptions, networkSpecOf
from whitechapel.train.side_options import addSideOptions, sideOptionsOf
from whitechapel.train.side_roles import SideRoles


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
    p.add_argument("--seed", type=int, default=0)
    addNetworkOptions(p, "the new player's")
    for side in game.sides:
        addOptions(p, SideRoles, prefix=side.value, side=side.value, opponent=side.opponent.value)
        addSideOptions(p, ImitateConfig, side)
    args = parseWithConfig(p, argv)
    sides = list(game.sides) if args.side == "both" else [game.side(args.side)]
    pools = {side.value: SideRoles(**optionsOf(SideRoles, args, prefix=side.value)).pool for side in game.sides}
    made = {side: WarmUpSide(networkSpecOf(args), sideOptionsOf(ImitateConfig, args, side)) for side in sides}
    warmUp(game, args.name, made, pools, args.seed)


if __name__ == "__main__":
    main()
