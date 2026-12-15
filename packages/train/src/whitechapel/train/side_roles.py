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
    teacherMaxRounds: the most rounds it copies the teacher in
      (doc/imitation-learning.md): 1 copies the teacher's own games; with more,
      each round after the first is on the network's own games, which the
      teacher labels (DAgger: what a teacher that sees what the side can't
      needs). A cap: the rounds stop sooner once one gains nothing beyond noise.
    pool: the side's fixed pool. In a league's population from its start and
      never pruned: the other side's first opponents, the yardstick the other
      side's mains are measured against, and the lower line of the side's bounds
      plot. The other side's teacher plays them while it is copied.
    A league's side also has a benchmark (LeagueSide), which only a league
    measures against."""

    teacher: str | None = option(
        default=None, helpText="what a new {side} network copies in the warm-up: a policy name or a checkpoint .pt"
    )
    teacherMaxRounds: int = option(
        default=1,
        helpText="the most rounds the warm-up copies the {side} teacher in: 1 from its own games; with more, "
        "each round after it from the new network's own games, which the teacher labels (DAgger); "
        "the rounds stop sooner once one gains nothing beyond noise",
    )
    pool: tuple[str, ...] = option(
        default=(),
        helpText="{side}'s fixed pool: policy names or checkpoints, in a league from its start and never pruned; "
        "the {opponent} teacher plays them",
    )
