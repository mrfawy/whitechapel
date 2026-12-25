from dataclasses import dataclass

from thoth.core.option import option


@dataclass(frozen=True)
class BenchmarkPool:
    """One population's table of a benchmark file (`[<side>] pool`): what an
    agent of the side is measured against, the other side's players (a
    symmetric game's one table: its own), each a bot's name or a checkpoint,
    with a weight after a colon (spec:weight, as a run's opponents)."""

    pool: tuple[str, ...] = option(
        default=(), helpText="what a {side} agent is measured against: each spec or spec:weight"
    )
