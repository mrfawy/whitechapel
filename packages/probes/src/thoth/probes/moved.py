import numpy as np

from thoth.agents.policy_change import policyChange
from thoth.core.observation_keys import ACTION_MASK
from thoth.probes.learner import Learner
from thoth.probes.moved_result import MovedResult
from thoth.probes.trained_player import trainedPlayer
from thoth.telemetry.probe import Probe
from thoth.telemetry.probe_context import ProbeContext
from thoth.telemetry.probe_registry import PROBES
from thoth.telemetry.trace_positions import positions

START = "init"  # the meta key of the checkpoint a run started from (train/run_outputs.py; None: a new network)


@PROBES.register("moved")
class Moved(Probe):
    """How far the learner's policy has moved from its start network, at its own
    positions: how often its likeliest move differs, the KL between them, its entropy.

    The learner is the trace's (probes/learner.py), a checkpoint: a run's
    evaluation network, whose meta names the checkpoint its run started from;
    both are asked from the seat the learner played each game in.
    At each of the learner's positions in the trace both networks are asked
    for their probabilities over the legal moves, and compared
    (agents/policy_change.py)."""

    result = MovedResult

    def measure(self, context: ProbeContext) -> MovedResult:
        learner = Learner.of(context.trace, context.game)
        startSpec = trainedPlayer(context, learner.side, learner.spec, probe=self.name).meta.get(START)
        if not startSpec:
            raise ValueError(f"{learner.spec} records no start network: its run began from a new one")
        changes = []
        for row in context.trace.games:
            seat = learner.seatIn(row)  # the learner's side, or either seat of a symmetric game
            end, start = (trainedPlayer(context, seat, spec, probe=self.name) for spec in (learner.spec, startSpec))
            for position in positions(context, row, side=seat):
                mask = position.env.observe(seat)[ACTION_MASK]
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
