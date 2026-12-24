from collections import defaultdict

import numpy as np

from whitechapel.core.observation_keys import OBSERVATION, PRIVILEGED
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.graph import JACK_SPOT, NODE_TYPES
from whitechapel.env.rl.observations.police_observation import POLICE_SPOT_FEATURES
from whitechapel.env.rl.probes.jack_spot_result import JackSpotResult
from whitechapel.env.rl.probes.spot_scores import SpotScores
from whitechapel.env.rl.side import Side
from whitechapel.telemetry.position import Position
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.trace_positions import positions

BELIEF, HEAD = "belief", "head"  # the two sources scored: the police's belief, their network's head
# the observation's table of the target's nodes (the spots), and its column of the belief: the head's prior
TABLE = next(nodeType.key for nodeType in NODE_TYPES if nodeType.name == JACK_SPOT.nodeType)
BELIEF_COLUMN = POLICE_SPOT_FEATURES.index("location_belief")


@PROBES.register("jack-spot")
class JackSpot(Probe):
    """How well the police locate Jack at their positions: the rank of his true
    spot under their belief and under their network's jack_spot head, and as
    one of how many spots.

    At each of the police's positions where Jack's spot is known, the
    distribution their observation holds (its location_belief column: the
    belief, the head's prior) and, for a police player with auxiliary heads,
    its head's (`Policy.auxiliary`), are scored against the truth the
    observation's privileged part holds (env/rl/probes/spot_scores.py), over
    the trace and per night."""

    result = JackSpotResult

    def measure(self, context: ProbeContext) -> JackSpotResult:
        scores: dict[int, dict[str, SpotScores]] = defaultdict(lambda: {BELIEF: SpotScores(), HEAD: SpotScores()})
        for row in context.trace.games:
            police = context.player(Side.police, row.players.get(Side.police.value, ""))
            for position in positions(context, row, side=Side.police, reads=police.reads):
                _score(position, police.auxiliary(position.env).get(JACK_SPOT.name), scores)
        nights = {str(night): _summaries(scores[night]) for night in sorted(scores)}
        belief, head = (_whole(scores, source) for source in (BELIEF, HEAD))
        return JackSpotResult(**self.resultFields(context), belief=belief, head=head, nights=nights)


def _score(position: Position, head: np.ndarray | None, scores: dict[int, dict[str, SpotScores]]) -> None:
    """One police position, scored by its night: nothing where Jack's spot is unknown."""
    env = position.env
    if not isinstance(env, WhitechapelEnv):
        raise TypeError(f"not a Whitechapel env: {type(env).__name__}")
    observation = env.observe(Side.police)[OBSERVATION]
    truth = np.asarray(observation[PRIVILEGED][JACK_SPOT.truth])
    if truth.sum() == 0:
        return
    spot = int(truth.argmax())
    byNight = scores[env.game.trackingFacade.night() + 1]  # numbered from 1, as the rulebook numbers them
    byNight[BELIEF].add(np.asarray(observation[TABLE])[:, BELIEF_COLUMN], spot)
    if head is not None:
        byNight[HEAD].add(head, spot)


def _whole(scores: dict[int, dict[str, SpotScores]], source: str) -> dict[str, float] | None:
    """One source's figures over every night."""
    return SpotScores.joined(byNight[source] for byNight in scores.values()).summary()


def _summaries(byNight: dict[str, SpotScores]) -> dict[str, dict[str, float] | None]:
    return {source: tally.summary() for source, tally in byNight.items()}
