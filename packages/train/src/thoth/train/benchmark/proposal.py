from dataclasses import dataclass

from thoth.train.benchmark.pool_proposal import PoolProposal


@dataclass(frozen=True)
class Proposal:
    """What a promotion of a game's benchmark version would do, pool by pool
    (PromotionRules); it writes nothing: a person approves it, with the
    command its text ends with."""

    game: str
    version: int
    pools: tuple[PoolProposal, ...]

    @property
    def due(self) -> bool:
        return any(pool.due for pool in self.pools)

    def approval(self) -> str | None:
        """The command that writes the promotion it proposes; None when it would add no one."""
        added, retired = [], []
        for pool in self.pools:
            added += [candidate.score.agent for candidate in pool.additions]
            retired += pool.retirements
        if not added:
            return None
        command = f"benchmark --game {self.game} promote --add {' '.join(dict.fromkeys(added))}"
        return command + (f" --retire {' '.join(dict.fromkeys(retired))}" if retired else "")

    def text(self) -> str:
        lines = [f"{self.game}'s benchmark v{self.version}: a promotion's proposal"]
        for pool in self.pools:
            lines += pool.lines()
        approval = self.approval()
        if approval is not None:
            lines.append(f"to approve it: {approval}")
        return "\n".join(lines)
