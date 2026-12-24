from torch import nn

from whitechapel.train.evaluation_log import EvaluationLog
from whitechapel.train.run_outputs import RunOutputs


class EvaluationCheckpoints:
    """A checkpoint of every evaluation's network, with the meta last.pt has
    (evaluations/<decisions>.pt in the run's folder): the network a probe
    replays to ask about that evaluation's positions, and where a run could
    resume from."""

    def __init__(self, outputs: RunOutputs, networks: tuple[nn.Module, nn.Module], log: EvaluationLog):
        self.outputs, self.networks, self.log = outputs, networks, log

    def beforeEvaluation(self, decisions: int) -> None:
        return

    def afterEvaluation(self, decisions: int) -> None:
        path = self.outputs.evaluationCheckpoint(decisions)
        self.outputs.save(str(path.relative_to(self.outputs.folder)), self.networks, self.log)
