"""The agreement probe (probes/agreement.py): how often the learner's recorded
move is each player's likeliest, at the learner's positions."""

from packages.probes.tests.toy_traces import network, recorded
from whitechapel.probes.agreement import Agreement
from whitechapel.probes.agreement_options import AgreementOptions
from whitechapel.probes.trace_context import TraceContext
from whitechapel.toy.toy_side import ToySide


def evaluated(tmp_path, runner: str):
    return recorded(
        tmp_path / "traces" / "eval-2",
        [{ToySide.runner: runner, ToySide.chaser: "random"}, {ToySide.runner: runner, ToySide.chaser: "greedy"}],
    )


def test_a_player_agrees_with_itself_everywhere(tmp_path):
    runner = network(tmp_path / "evaluations" / "2.pt", ToySide.runner)  # it played its likeliest moves
    trace = evaluated(tmp_path, runner)
    result = Agreement(AgreementOptions(players=[runner])).measure(TraceContext.of(trace))
    assert result.agreement == {runner: 1.0}
    assert result.positions == sum(decision.side == "runner" for decision in trace.decisions)
    assert (result.side, result.learner) == ("runner", runner)


def test_each_player_has_its_share_and_the_same_every_time(tmp_path):
    runner = network(tmp_path / "evaluations" / "2.pt", ToySide.runner)
    trace = evaluated(tmp_path, runner)
    agreement = Agreement(AgreementOptions(players=["random", "greedy"]))
    first, again = (agreement.measure(TraceContext.of(trace)) for _ in range(2))
    assert list(first.agreement) == ["random", "greedy"]
    assert all(0 <= share <= 1 for share in first.agreement.values())
    assert first == again
    assert first.numbers() == first.agreement


def test_its_players_are_random_unless_set():
    assert AgreementOptions().players == ["random"]
