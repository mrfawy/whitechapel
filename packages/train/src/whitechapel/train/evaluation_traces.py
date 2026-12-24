from whitechapel.agents.paths import portable
from whitechapel.telemetry.trace import Trace
from whitechapel.telemetry.trace_files import writeTrace
from whitechapel.train.env_tallies import EnvTallies
from whitechapel.train.run_outputs import RunOutputs


class EvaluationTraces:
    """A PPO run's evaluations traced (telemetry on, doc/telemetry.md): before
    each one every test env (TracedSingleAgentEnv) gets a new trace and the
    learner's player spec, the checkpoint of the network it plays
    (evaluations/<decisions>.pt); after it their games are written as one
    trace, traces/eval-<decisions>.games.parquet and .decisions.parquet."""

    def __init__(self, testEnvs: EnvTallies, outputs: RunOutputs):
        self.testEnvs, self.outputs = testEnvs, outputs

    def beforeEvaluation(self, decisions: int) -> None:
        # relative to the root, as the league's records, so a trace copied to another machine replays there
        self.testEnvs.set_env_attr("learner", portable(self.outputs.evaluationCheckpoint(decisions)))
        self.testEnvs.set_env_attr("trace", Trace.of(RunOutputs.traceName(decisions), self.outputs.request.game))

    def afterEvaluation(self, decisions: int) -> None:
        trace = Trace.joined(RunOutputs.traceName(decisions), self.testEnvs.get_env_attr("trace"))
        writeTrace(trace, self.outputs.evaluationTrace(decisions))
