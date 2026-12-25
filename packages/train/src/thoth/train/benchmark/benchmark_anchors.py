from dataclasses import dataclass

from thoth.core.option import option


@dataclass(frozen=True)
class BenchmarkAnchors:
    """One population's table of a benchmark's config (`[<side>] anchors`):
    the members of the pool an agent of the side is measured against that
    never change, the other side's players (a symmetric game's one table: its
    own), each a bot's name or a checkpoint, with a weight after a colon
    (spec:weight, as a run's opponents)."""

    anchors: tuple[str, ...] = option(
        default=(), helpText="the members of a {side} agent's pool that never change: each spec or spec:weight"
    )
