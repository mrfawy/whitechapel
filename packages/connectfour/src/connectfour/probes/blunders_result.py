from dataclasses import dataclass

from connectfour.probes.blunder_tally import (
    ALLOWED_FORKS,
    BLOCK_CHANCES,
    FORK_CHANCES,
    FORKS_FACED,
    GIVEN_WINS,
    GUARD_CHANCES,
    MISSED_BLOCKS,
    MISSED_FORKS,
    MISSED_WINS,
    SAFE_CHANCES,
    WIN_CHANCES,
)
from thoth.telemetry.probe_result import ProbeResult

RATES = (
    (MISSED_WINS, WIN_CHANCES),
    (MISSED_BLOCKS, BLOCK_CHANCES),
    (GIVEN_WINS, SAFE_CHANCES),
    (MISSED_FORKS, FORK_CHANCES),
    (ALLOWED_FORKS, GUARD_CHANCES),
)


@dataclass(frozen=True)
class BlundersResult(ProbeResult):
    """The `blunders` probe's answer: each player's chances, blunders and forks faced (blunder_tally.py),
    by its spec, over the trace's games, both seats together."""

    players: dict[str, dict[str, int]]

    def rates(self, player: str) -> dict[str, float]:
        """A player's share of each kind of chance it blundered: 0 where it had none."""
        counts = self.players[player]
        return {blunder: counts[blunder] / counts[chances] if counts[chances] else 0.0 for blunder, chances in RATES}

    def facedForks(self, player: str) -> float:
        """The share of a player's decisions at which it faced a fork: already lost."""
        counts = self.players[player]
        return counts[FORKS_FACED] / counts["decisions"] if counts["decisions"] else 0.0

    def numbers(self) -> dict[str, float]:
        """Each player's blunder rates and share of forks faced, as "<player>:<name>"."""
        numbers: dict[str, float] = {}
        for player in self.players:
            numbers |= {f"{player}:{blunder}": rate for blunder, rate in self.rates(player).items()}
            numbers[f"{player}:{FORKS_FACED}"] = self.facedForks(player)
        return numbers

    def text(self) -> str:
        return "\n".join(self.line(player) for player in self.players)

    def line(self, player: str) -> str:
        """One player's blunders in a sentence."""
        counts = self.players[player]
        parts = (f"{counts[blunder]} of {counts[chances]} {blunder}" for blunder, chances in RATES)
        faced = f"faced {counts[FORKS_FACED]} forks"
        return f"{player}, over {counts['decisions']} decisions: " + "; ".join((*parts, faced)) + "."
