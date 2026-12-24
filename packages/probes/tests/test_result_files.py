"""Each of this package's probes' results saved beside its trace and read
back through PROBES as its own class (telemetry/result_files.py)."""

from packages.probes.tests.toy_traces import network, recorded
from whitechapel.probes.agreement import Agreement
from whitechapel.probes.agreement_options import AgreementOptions
from whitechapel.probes.critic import Critic
from whitechapel.probes.kinds import Kinds
from whitechapel.probes.moved import Moved
from whitechapel.probes.rewards import Rewards
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.telemetry.result_files import readResult, writeResult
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
        Critic(NoOptions()),
    ]
    for probe in probes:
        result = probe.measure(context)
        read = readResult(writeResult(result, base))
        assert type(read) is type(result)
        assert read == result
