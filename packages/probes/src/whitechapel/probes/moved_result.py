from dataclasses import dataclass

from whitechapel.telemetry.player_spec import shortSpec
from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.text_table import count


@dataclass(frozen=True)
class MovedResult(ProbeResult):
    """The `moved` probe's answer, at the learner's positions in the trace:

    - side, learner, start: the learner's side, its network's spec and its start network's;
    - positions: how many there were;
    - changed: the share where its likeliest legal move isn't the start's;
    - klFromStart: the mean KL of its legal-move probabilities from the start's (in nats);
    - entropy: its mean entropy over the legal moves (in nats: how undecided it plays).

    changed and klFromStart near 0: training barely moved the policy."""

    side: str
    learner: str
    start: str
    positions: int
    changed: float
    klFromStart: float
    entropy: float

    def numbers(self) -> dict[str, float]:
        return {
            "positions": self.positions,
            "changed": self.changed,
            "klFromStart": self.klFromStart,
            "entropy": self.entropy,
        }

    def text(self) -> str:
        return (
            f"At {self.side}'s {count(self.positions)} positions, {shortSpec(self.learner)} plays another "
            f"likeliest move than its start ({shortSpec(self.start)}) at {self.changed:.1%} of them. The KL "
            f"of its move probabilities from the start's is {self.klFromStart:.4f} nats on average, and its "
            f"entropy {self.entropy:.3f} nats."
        )
