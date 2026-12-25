from dataclasses import dataclass

from thoth.core.option import option


@dataclass(frozen=True)
class SideRoles:
    """The side's pool, in its table of league.toml
    (`[jack]`, `[police]` for Whitechapel: one table per side the game declares):
    policy specs, each a registered name or a checkpoint .pt (agents.makePolicy).
    An option, added once per side.

    pool: the side's fixed pool. In a league's population from its start and
      never pruned: the other side's first opponents, the yardstick the other
      side's mains are measured against, and the lower line of the side's bounds
      plot.
    A league's side also has a benchmark (LeagueSide), which only a league
    measures against."""

    pool: tuple[str, ...] = option(
        default=(),
        helpText="{side}'s fixed pool: policy names or checkpoints, in a league from its start and never pruned",
    )
