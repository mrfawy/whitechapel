from dataclasses import dataclass

from whitechapel.telemetry.player_spec import shortSpec
from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.text_table import count


@dataclass(frozen=True)
class AgreementResult(ProbeResult):
    """The `agreement` probe's answer, at the learner's positions in the trace:
    the learner's side and spec, how many positions there were, and for each
    player (by its spec) the share of them where its likeliest move is the
    one the learner played."""

    side: str
    learner: str
    positions: int
    agreement: dict[str, float]

    def numbers(self) -> dict[str, float]:
        """Each player's agreement, by its spec."""
        return dict(self.agreement)

    def text(self) -> str:
        players = ", ".join(f"{shortSpec(spec)} {share:.1%}" for spec, share in self.agreement.items())
        return (
            f"At {self.side}'s {count(self.positions)} positions, the share where {shortSpec(self.learner)}'s move "
            f"is each player's likeliest: {players}."
        )
