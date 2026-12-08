from dataclasses import dataclass


@dataclass(frozen=True)
class ImitationResult:
    """What an imitation stage produced: the network's win rate against the
    stage's opponents, the teacher's against the same games, and how often the
    network's likeliest move is the teacher's on decisions it didn't train on."""

    rate: float
    teacherRate: float
    agreement: float
    passShare: float

    @property
    def passed(self) -> bool:
        return self.rate >= self.passShare * self.teacherRate
