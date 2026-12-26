from dataclasses import dataclass

from thoth.train.benchmark.benchmark_score import percent
from thoth.train.benchmark.challenger import Challenger


@dataclass(frozen=True)
class PoolShowdown:
    """One pool's showdown for its challenger slots (Showdown): the pool's
    population (by its side's value), its slots, every candidate ranked best
    first, and the challengers that hold the slots now. The best `slots` of
    the candidates hold them; the rest leave."""

    side: str
    slots: int
    ranked: tuple[Challenger, ...]
    current: tuple[str, ...]

    @property
    def chosen(self) -> tuple[Challenger, ...]:
        """The candidates that hold the slots, best first."""
        return self.ranked[: self.slots]

    @property
    def replaced(self) -> tuple[str, ...]:
        """The challengers of now that leave the slots."""
        chosen = {challenger.agent for challenger in self.chosen}
        return tuple(agent for agent in self.current if agent not in chosen)

    @property
    def changed(self) -> bool:
        """Whether the slots would be held by others than now."""
        return {challenger.agent for challenger in self.chosen} != set(self.current)

    def lines(self) -> list[str]:
        """The showdown in words: what changes, then each candidate's rank, score and outcome."""
        entering = [c.agent for c in self.chosen if c.agent not in self.current]
        change = (
            f"{', '.join(entering)} in; {', '.join(self.replaced) or 'no one'} out" if self.changed else "unchanged"
        )
        lines = [f"{self.side}'s pool, {self.slots} challenger slots: {change}"]
        for rank, challenger in enumerate(self.ranked, 1):
            outcome = "a slot" if rank <= self.slots else "out"
            lines.append(
                f"  {rank}. {challenger.agent} as {challenger.side}: {percent(challenger.estimate)}, {outcome}"
            )
        return lines
