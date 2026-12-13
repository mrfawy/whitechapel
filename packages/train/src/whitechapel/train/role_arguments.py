"""Each side's teacher, pool and benchmark (train/side_roles.py) as command-line
options: `--<side>-teacher`, `--<side>-pool`, `--<side>-benchmark`, which a
config file sets in the side's table (`teacher = ...` under `[police]`)."""

import argparse

from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.side_roles import SideRoles


def addRoleArguments(parser: argparse.ArgumentParser, game: Game, benchmark: bool = True) -> None:
    """The options of each side's roles; `benchmark` False for a command that measures against none."""
    for side in game.sides:
        parser.add_argument(
            f"--{side.value}-teacher",
            default=None,
            dest=_dest(side, "teacher"),
            help=f"what a new {side.value} network copies in the warm-up: a policy name or a checkpoint .pt",
        )
        parser.add_argument(
            f"--{side.value}-pool",
            nargs="*",
            default=[],
            dest=_dest(side, "pool"),
            help=f"{side.value}'s fixed pool: policy names or checkpoints, in a league from its start and never "
            f"pruned; the {side.opponent.value} teacher plays them",
        )
        if benchmark:
            parser.add_argument(
                f"--{side.value}-benchmark",
                default=None,
                dest=_dest(side, "benchmark"),
                help=f"what {side.value} is measured against and never plays (the bounds plot's upper line)",
            )


def rolesOf(args: argparse.Namespace, game: Game) -> dict[str, SideRoles]:
    """Each side's roles, by side value, as the options give them."""
    return {
        side.value: SideRoles(
            teacher=getattr(args, _dest(side, "teacher")),
            pool=tuple(getattr(args, _dest(side, "pool"))),
            benchmark=getattr(args, _dest(side, "benchmark"), None),
        )
        for side in game.sides
    }


def _dest(side: Side, role: str) -> str:
    return f"{side.value}_{role}"
