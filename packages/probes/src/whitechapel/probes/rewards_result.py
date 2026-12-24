from dataclasses import dataclass

from whitechapel.telemetry.player_spec import shortSpec
from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.text_table import count


@dataclass(frozen=True)
class RewardsResult(ProbeResult):
    """The `rewards` probe's answer, over `games` games played again with the
    learner's run's reward settings (`rewards`, its fields): each side's mean
    reward per game by its parts (outcome, events, shaping, shapingMoved:
    probes/reward_parts.py), by the side's name, and the learner's (side,
    learner) by its opponent's spec."""

    side: str
    learner: str
    games: int
    rewards: dict[str, object]
    perSide: dict[str, dict[str, float]]
    perOpponent: dict[str, dict[str, float]]

    def numbers(self) -> dict[str, float]:
        """Each side's mean parts per game, as "<side>:<part>"."""
        numbers: dict[str, float] = {}
        for side, parts in self.perSide.items():
            numbers |= {f"{side}:{part}": value for part, value in parts.items()}
        return numbers

    def text(self) -> str:
        sides = "; ".join(f"{side}: {_parts(parts)}" for side, parts in self.perSide.items())
        opponents = "; ".join(f"{shortSpec(spec)}: {_parts(parts)}" for spec, parts in self.perOpponent.items())
        return (
            f"Mean reward per game over {count(self.games)} games, by its parts: {sides}. "
            f"{self.side}'s ({shortSpec(self.learner)}) by opponent: {opponents}."
        )


def _parts(parts: dict[str, float]) -> str:
    return ", ".join(f"{part} {value:+.3f}" for part, value in parts.items())
