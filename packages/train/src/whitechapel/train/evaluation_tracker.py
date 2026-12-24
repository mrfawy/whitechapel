from collections.abc import Sequence

from whitechapel.train.env_tallies import EnvTallies
from whitechapel.train.evaluation_listener import EvaluationListener
from whitechapel.train.evaluation_log import EvaluationLog
from whitechapel.train.patience import Patience
from whitechapel.train.tally import Tally


class EvaluationTracker:
    """A PPO run's evaluations, from the real outcomes the test envs counted, not
    from returns: a return mixes in the game's event rewards.

    Tianshou calls `beforeTest` before each evaluation (its test_fn: the envs'
    tallies start from zero), `evaluate` after it (its compute_score_fn: the
    rate, into the run's EvaluationLog and its Patience) and `stop` then (its
    stop_fn: the patience has run out). The test envs count each opponent's
    games apart, in the order of the log's labels. Its `listeners` are told
    before each evaluation's games and after it is recorded (its checkpoint,
    its traces)."""

    def __init__(
        self,
        testEnvs: EnvTallies,
        log: EvaluationLog,
        patience: Patience,
        listeners: Sequence[EvaluationListener] = (),
    ):
        self.testEnvs, self.log, self.patience, self.listeners = testEnvs, log, patience, listeners
        self.decisions = 0  # the learner's decisions so far

    def beforeTest(self, epoch: int, decisions: int | None) -> None:
        self.decisions = decisions or 0
        self.testEnvs.set_env_attr("tallies", [Tally() for _ in self.log.labels])
        for listener in self.listeners:
            listener.beforeEvaluation(self.decisions)

    def evaluate(self, stats: object) -> float:
        record = self.log.record(self.decisions, self._perOpponent())
        self.patience.observe(self.decisions, record)
        for listener in self.listeners:
            listener.afterEvaluation(self.decisions)
        return record.rate

    def stop(self, score: float) -> bool:
        """Whether the run stops here (the best score, which Tianshou passes, aside)."""
        return self.patience.exhausted

    def _perOpponent(self) -> list[Tally]:
        """Each opponent's games in this evaluation, from every test env's tallies, in the order of the labels."""
        return [sum(column, Tally()) for column in zip(*self.testEnvs.get_env_attr("tallies"), strict=True)]
