"""Each of this package's probes' results saved beside its trace and read
back through PROBES as its own class (telemetry/result_files.py)."""

from packages.probes.tests.toy_traces import network, recorded
from whitechapel.probes.agreement import Agreement
from whitechapel.probes.agreement_options import AgreementOptions
from whitechapel.probes.critic import Critic
from whitechapel.probes.critic_options import CriticOptions
from whitechapel.probes.kinds import Kinds
from whitechapel.probes.moved import Moved
from whitechapel.probes.rewards import Rewards
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.telemetry.result_files import keptResult, readResult, resultPath, writeResult
from whitechapel.toy.toy_side import ToySide


def test_every_probes_result_reads_back_equal_as_its_own_class(tmp_path):
    path = tmp_path / "evaluations" / "2.pt"
    runner = network(path, ToySide.runner, start=str(path))
    base = tmp_path / "traces" / "eval-2"
    context = TraceContext.of(recorded(base, [{ToySide.runner: runner, ToySide.chaser: "greedy"}]))
    probes = [
        Kinds(NoOptions()),
        Moved(NoOptions()),
        Agreement(AgreementOptions(players=["random", runner])),
        Rewards(NoOptions()),
        Critic(CriticOptions(fresh=True, epochs=1)),
    ]
    for probe in probes:
        result = probe.measure(context)
        read = readResult(writeResult(result, base))
        assert type(read) is type(result)
        assert read == result


def test_a_kept_result_is_read_back_only_for_the_settings_it_was_measured_with(tmp_path):
    base = tmp_path / "traces" / "eval-0"
    games = [{ToySide.runner: "random", ToySide.chaser: "greedy"}, {ToySide.runner: "random", ToySide.chaser: "random"}]
    context = TraceContext.of(recorded(base, games))  # the random runner played every game: the learner
    probe = Agreement(AgreementOptions(players=["greedy"]))
    assert keptResult(probe, base) is None  # nothing kept yet
    result = probe.measure(context)
    writeResult(result, base)
    assert keptResult(probe, base) == result
    assert keptResult(Agreement(AgreementOptions(players=["random"])), base) is None  # another question
    resultPath(base, "agreement").write_text('{"probe": "agreement", "trace": "eval-0"}')
    assert keptResult(probe, base) is None  # not a result this code reads: measured again
