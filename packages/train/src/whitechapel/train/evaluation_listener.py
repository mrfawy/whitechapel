from typing import Protocol


class EvaluationListener(Protocol):
    """What else a PPO run does at each evaluation, besides measuring it
    (train/evaluation_tracker.py): told before its games and after them, with
    the learner's decisions so far."""

    def beforeEvaluation(self, decisions: int) -> None: ...

    def afterEvaluation(self, decisions: int) -> None: ...
