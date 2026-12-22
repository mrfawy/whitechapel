from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class PopulationRoles:
    """What a population's table in a config names (`[player.jack]`,
    `[player.police]` for an asymmetric game, one table per population;
    `[player]` for a symmetric one) in league.toml and network_select.toml,
    each a policy spec: a registered name, or a checkpoint .pt
    (agents.makePolicy). Each is an option, added once per population.

    teacher: what the population's new network copies in the warm-up
      (doc/rl-review.md R6.6); without one, no warm-up can be made for it.
    teacherMaxRounds: the most rounds it copies the teacher in
      (doc/imitation-learning.md): 1 copies the teacher's own games; with more,
      each round after the first is on the network's own games, which the
      teacher labels (DAgger). A cap: the rounds stop sooner once one gains
      nothing beyond noise.
    pool: the population's fixed players. In a league from its start and never
      pruned: its opponents' first opponents, the yardstick its opponents' mains
      are measured against (in a symmetric game, its own), and the lower line of
      its bounds plot. Its opponents' teacher plays them while it is copied.
    A league's population also has a benchmark (LeaguePopulation), which only a
    league measures against."""

    teacher: str | None = option(
        default=None,
        helpText="what a new {population} network copies in the warm-up: a policy name or a checkpoint .pt",
    )
    teacherMaxRounds: int = option(
        default=1,
        helpText="the most rounds the warm-up copies the {population} teacher in: 1 from its own games; with more, "
        "each round after it from the new network's own games, which the teacher labels (DAgger); "
        "the rounds stop sooner once one gains nothing beyond noise",
    )
    pool: tuple[str, ...] = option(
        default=(),
        helpText="{population}'s fixed players: policy names or checkpoints, in a league from its start and never "
        "pruned; {opponent}'s yardstick, which the {opponent} teacher plays",
    )
