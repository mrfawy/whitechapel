"""The contracts on the channel (research/contracts/): a verdict's rule, and every payload read back the same."""

from pathlib import Path

import pytest

from whitechapel.research.contracts import codec
from whitechapel.research.contracts.change import Change
from whitechapel.research.contracts.custom_probe import CustomProbe
from whitechapel.research.contracts.decision import Decision
from whitechapel.research.contracts.diagnosis import Diagnosis
from whitechapel.research.contracts.gate_result import GateResult
from whitechapel.research.contracts.question import Question
from whitechapel.research.contracts.result import Result
from whitechapel.research.contracts.settled_change import SettledChange
from whitechapel.research.contracts.trend import Trend
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.contracts.verdict import Verdict


def test_a_verdict_is_better_or_worse_only_beyond_the_noise():
    assert Verdict.judged("p", 0.60, 0.50, 0.07).result == Result.better
    assert Verdict.judged("p", 0.55, 0.50, 0.07).result == Result.level
    assert Verdict.judged("p", 0.40, 0.50, 0.07).result == Result.worse
    assert Verdict.judged("p", 0.40, None, 0.07).result == Result.level  # nothing to compare with yet


def test_a_decision_reads_back_the_same_from_its_payload():
    decision = Decision(
        Trend.stalled, Unit("l2", UnitKind.warmupRound, 1), Change("abc", "h", "e", 2), (Question("q?", "d"),)
    )
    assert codec.decisionOf(codec.decisionPayload(decision)) == decision
    unchanged = Decision(Trend.learning, None, None, (), default=True)
    assert codec.decisionOf(codec.decisionPayload(unchanged)) == unchanged


def test_verdicts_a_diagnosis_and_a_gate_result_read_back_the_same():
    verdicts = (Verdict.judged("a", 0.6, 0.5, 0.05), Verdict.judged("b", 0.4, None, 0.05))
    assert codec.verdictsOf(codec.verdictsPayload(verdicts)) == verdicts
    diagnosis = Diagnosis(("moved a lot",), Path("runs.txt"))
    assert codec.diagnosisOf(codec.diagnosisPayload(diagnosis)) == diagnosis
    result = GateResult("abc", accepted=False, reason="harness")
    assert codec.gateOf(codec.gatePayload(result)) == result


def test_a_decision_that_breaks_the_contract_says_so():
    with pytest.raises(ValueError):
        codec.decisionOf({"judged": "bored", "next": None, "change": None})
    with pytest.raises(KeyError):
        codec.decisionOf({"next": None})


def test_a_decisions_custom_probes_read_back_the_same():
    probe = CustomProbe("p", "probes/p.py", "abc", "q?", "f")
    decision = Decision(Trend.learning, None, None, (), (probe,))
    assert codec.decisionOf(codec.decisionPayload(decision)).probes == (probe,)


def test_a_decisions_settled_changes_read_back_the_same_and_only_as_kept_or_discarded():
    settled = SettledChange("c1", "discarded", "level for two generations, as the trend before it")
    decision = Decision(Trend.stalled, None, None, (), (), (settled,))
    assert codec.decisionOf(codec.decisionPayload(decision)).settled == (settled,)
    with pytest.raises(ValueError, match="kept, discarded"):
        SettledChange("c1", "maybe", "why")
