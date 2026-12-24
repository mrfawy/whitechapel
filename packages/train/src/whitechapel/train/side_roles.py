from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class SideRoles:
    """The side's pool, in its table of league.toml and network_select.toml
    (`[jack]`, `[police]` for Whitechapel: one table per side the game declares):
    policy specs, each a registered name or a checkpoint .pt (agents.makePolicy).
    An option, added once per side.

    pool: the side's fixed pool. In a league's population from its start and
      never pruned: the other side's first opponents, the yardstick the other
      side's mains are measured against, and the lower line of the side's bounds
      plot. The other side's teacher plays them while it is copied (the
      warm-up's training opponents).
    What a side's warm-up copies is its `[<side>.imitate]` table (ImitateConfig);
    a league's side also has a benchmark (LeagueSide), which only a league
    measures against."""

    pool: tuple[str, ...] = option(
        default=(),
        helpText="{side}'s fixed pool: policy names or checkpoints, in a league from its start and never pruned; "
        "the {opponent} teacher plays them",
    )
