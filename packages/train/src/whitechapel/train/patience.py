from whitechapel.train.win_record import WinRecord


class Patience:
    """When a PPO run stops before its budget (PPOSchedule.patience): once
    `evaluations` evaluations in a row show no gain beyond noise over the
    reference, the run has stopped making progress; 0 never stops it (the whole
    budget). The reference is the last evaluation that counted as a gain (at
    first, the start network's): an evaluation gains when its rate is above the
    reference's by more than two standard errors of their difference
    (Estimate.clearlyAbove, the trainer's one rule, as an imitation's epochs
    stop). A fixed reference, not the highest rate seen, so slow, steady
    progress adds up against it instead of being stopped (40%, 44%, 48% gains
    at 48%), and a lucky high evaluation raises no bar. It stops on no
    progress, never on success (doc/experiments.md)."""

    def __init__(self, evaluations: int):
        self.evaluations = evaluations
        self.reference: WinRecord | None = None  # the last evaluation that counted as a gain
        self.stale = 0  # evaluations in a row without a gain beyond noise over the reference
        self.gainedAt = 0  # the decisions of the reference

    def observe(self, decisions: int, record: WinRecord) -> None:
        """An evaluation after `decisions`, its record over every eval game."""
        if self.reference is not None and not record.estimate().clearlyAbove(self.reference.estimate()):
            self.stale += 1
            return
        self.reference, self.stale, self.gainedAt = record, 0, decisions

    @property
    def exhausted(self) -> bool:
        """Whether the run should stop: its patience has run out."""
        return self.evaluations > 0 and self.stale >= self.evaluations

    def stopReason(self, budget: int) -> str:
        """Why the run ended: no progress, or its budget spent."""
        if self.exhausted:
            return (
                f"no progress since {self.gainedAt:,} decisions: {self.stale} evaluations in a row "
                "without a gain beyond noise"
            )
        return f"budget spent ({budget:,} decisions)"
