"""The probes that ask about the learner, on a symmetric game's trace whose
learner switches seats between games (probes/learner.py): each asks it, and
replays its positions, from the seat it played in each game."""

from collections.abc import Mapping

import pytest

from packages.probes.tests.seated_traces import seatedNetwork, seatedTrace
from thoth.probes.agreement import Agreement
from thoth.probes.agreement_options import AgreementOptions
from thoth.probes.critic import Critic
from thoth.probes.critic_options import CriticOptions
from thoth.probes.moved import Moved
from thoth.probes.rewards import Rewards
from thoth.probes.trace_context import TraceContext
from thoth.telemetry.no_options import NoOptions
from thoth.telemetry.trace import Trace


def learnersDecisions(trace: Trace, learner: str) -> int:
    """How many decisions the learner made over the trace, from whichever seat."""
    return sum(row.players[decision.side] == learner for row in trace.games for decision in trace.decisionsOf(row))


def test_moved_compares_the_learner_with_its_start_at_its_positions_in_either_seat(tmp_path):
    path = tmp_path / "evaluations" / "2.pt"
    learner = seatedNetwork(path, start=str(path))
    trace = seatedTrace(tmp_path / "traces" / "eval-2", learner)
    result = Moved(NoOptions()).measure(TraceContext.of(trace))
    assert result.positions == learnersDecisions(trace, learner)
    assert (result.changed, result.klFromStart) == (0.0, pytest.approx(0.0, abs=1e-12))
    assert result.side == "cross"


def test_agreement_asks_each_player_from_the_seat_the_learner_played(tmp_path):
    learner = seatedNetwork(tmp_path / "evaluations" / "2.pt")  # it played its likeliest moves, from either seat
    trace = seatedTrace(tmp_path / "traces" / "eval-2", learner)
    result = Agreement(AgreementOptions(players=[learner])).measure(TraceContext.of(trace))
    assert result.agreement == {learner: 1.0} and result.positions == learnersDecisions(trace, learner)


def test_rewards_keep_the_learners_outcome_whichever_seat_it_played(tmp_path):
    learner = seatedNetwork(tmp_path / "evaluations" / "2.pt")
    trace = seatedTrace(tmp_path / "traces" / "eval-2", learner)
    result = Rewards(NoOptions()).measure(TraceContext.of(trace))
    outcomes = [_learnersOutcome(row.winner, row.players, learner) for row in trace.games]
    assert list(result.perOpponent) == ["random"]
    assert result.perOpponent["random"]["outcome"] == pytest.approx(sum(outcomes) / len(outcomes))


def test_the_critic_judges_every_position_of_the_learner_in_either_seat(tmp_path):
    learner = seatedNetwork(tmp_path / "evaluations" / "2.pt")
    trace = seatedTrace(tmp_path / "traces" / "eval-2", learner)
    result = Critic(CriticOptions()).measure(TraceContext.of(trace))
    assert result.positions == learnersDecisions(trace, learner)


def _learnersOutcome(winner: str, players: Mapping[str, str], learner: str) -> float:
    """The learner's outcome of a traced game: +1 won, -1 lost, 0 drawn."""
    if winner not in players:
        return 0.0
    return 1.0 if players[winner] == learner else -1.0
