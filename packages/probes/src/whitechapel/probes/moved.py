import numpy as np

from whitechapel.agents.policy_change import policyChange
from whitechapel.core.observation_keys import ACTION_MASK
from whitechapel.probes.learner import Learner
from whitechapel.probes.moved_result import MovedResult
from whitechapel.probes.trained_player import trainedPlayer
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.trace_positions import positions

START = "init"  # the meta key of the checkpoint a run started from (train/run_outputs.py; None: a new network)


@PROBES.register("moved")
class Moved(Probe):
    """How far the learner's policy has moved from its start network, at its own
    positions: how often its likeliest move differs, the KL between them, its entropy.

    The learner is the trace's (probes/learner.py), a checkpoint: a run's
    evaluation network, whose meta names the checkpoint its run started from.
    At each of the learner's positions in the trace both networks are asked
    for their probabilities over the legal moves, and compared as a run's
    diagnostics compare them (agents/policy_change.py)."""

    result = MovedResult

    def measure(self, context: ProbeContext) -> MovedResult:
        learner = Learner.of(context.trace, context.game)
        end = trainedPlayer(context, learner.side, learner.spec, probe=self.name)
        startSpec = end.meta.get(START)
        if not startSpec:
            raise ValueError(f"{learner.spec} records no start network: its run began from a new one")
        start = trainedPlayer(context, learner.side, startSpec, probe=self.name)
        changes = []
        for row in context.trace.games:
            for position in positions(context, row, side=learner.side):
                mask = position.env.observe(learner.side)[ACTION_MASK]
                changes.append(policyChange(end, start, position.env, mask))
        changed, kl, entropy = np.mean(np.array(changes), axis=0) if changes else (0.0, 0.0, 0.0)
        return MovedResult(
            **self.resultFields(context),
            side=learner.side.value,
            learner=learner.spec,
            start=startSpec,
            positions=len(changes),
            changed=float(changed),
            klFromStart=float(kl),
            entropy=float(entropy),
        )
