from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class SideRoles:
    """What a side's table in a config names (`[jack]`, `[police]` for
    Whitechapel: one table per side the game declares) in league.toml and
    network_select.toml, each a policy spec: a registered name, or a checkpoint
    .pt (agents.makePolicy). Each is an option, added once per side.

    teacher: what the side's new network copies in the warm-up (doc/rl-review.md
      R6.6); without one, no warm-up can be made for the side.
    pool: the side's fixed pool. In a league's population from its start and
      never pruned: the other side's first opponents, the yardstick the other
      side's mains are measured against, and the lower line of the side's bounds
      plot. The other side's teacher plays them while it is copied.
    benchmark: what the side is measured against and never plays: the upper line
      of its bounds plot (Whitechapel's police: the cheater, which knows where
      Jack is); None for none."""

    teacher: str | None = option(
        default=None, helpText="what a new {side} network copies in the warm-up: a policy name or a checkpoint .pt"
    )
    pool: tuple[str, ...] = option(
        default=(),
        helpText="{side}'s fixed pool: policy names or checkpoints, in a league from its start and never pruned; "
        "the {opponent} teacher plays them",
    )
    benchmark: str | None = option(
        default=None, helpText="what {side} is measured against and never plays (the bounds plot's upper line)"
    )
