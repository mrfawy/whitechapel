"""The contracts as JSON payloads on the channel, and back: plain values only,
so the store holds what a person can read."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from whitechapel.research.contracts.briefing import Briefing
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


def unitOf(payload: dict[str, Any]) -> Unit:
    return Unit(str(payload["league"]), UnitKind(payload["unit"]), int(payload["number"]))


def unitPayload(unit: Unit) -> dict[str, Any]:
    return {"league": unit.league, "unit": unit.kind.value, "number": unit.number}


def verdictsPayload(verdicts: tuple[Verdict, ...]) -> dict[str, Any]:
    return {
        "verdicts": [
            {"population": v.population, "result": v.result.value, "score": v.score, "bestSoFar": v.bestSoFar,
             "noise": v.noise}
            for v in verdicts
        ]
    }  # fmt: skip


def verdictsOf(payload: dict[str, Any]) -> tuple[Verdict, ...]:
    return tuple(
        Verdict(v["population"], Result(v["result"]), float(v["score"]), v["bestSoFar"], float(v["noise"]))
        for v in payload["verdicts"]
    )


def diagnosisPayload(diagnosis: Diagnosis) -> dict[str, Any]:
    return {"findings": list(diagnosis.findings), "report": str(diagnosis.report) if diagnosis.report else None}


def diagnosisOf(payload: dict[str, Any]) -> Diagnosis:
    report = payload.get("report")
    return Diagnosis(tuple(str(f) for f in payload["findings"]), Path(report) if report else None)


def decisionPayload(decision: Decision) -> dict[str, Any]:
    change = decision.change
    return {
        "judged": decision.judged.value,
        "next": unitPayload(decision.next) if decision.next is not None else None,
        "change": None if change is None else {
            "commit": change.commit, "hypothesis": change.hypothesis, "expects": change.expects,
            "judgedAfter": change.judgedAfter,
        },
        "questions": [{"text": q.text, "default": q.default} for q in decision.questions],
        "probes": [asdict(probe) for probe in decision.probes],
        "settled": [asdict(change) for change in decision.settled],
        "default": decision.default,
    }  # fmt: skip


def decisionOf(payload: dict[str, Any]) -> Decision:
    """A decision from its payload; ValueError (or KeyError) when it breaks the contract."""
    change = payload.get("change")
    nextUnit = payload.get("next")
    return Decision(
        judged=Trend(payload["judged"]),
        next=unitOf(nextUnit) if nextUnit else None,
        change=None if not change else Change(
            str(change["commit"]), str(change["hypothesis"]), str(change["expects"]), int(change["judgedAfter"])
        ),
        questions=tuple(Question(str(q["text"]), str(q["default"])) for q in payload.get("questions", [])),
        probes=tuple(CustomProbe(**{k: str(v) for k, v in p.items()}) for p in payload.get("probes", [])),
        settled=tuple(SettledChange(**{k: str(v) for k, v in c.items()}) for c in payload.get("settled", [])),
        default=bool(payload.get("default", False)),
    )  # fmt: skip


def gatePayload(result: GateResult) -> dict[str, Any]:
    return {"commit": result.commit, "accepted": result.accepted, "reason": result.reason}


def gateOf(payload: dict[str, Any]) -> GateResult:
    return GateResult(str(payload["commit"]), bool(payload["accepted"]), str(payload["reason"]))


def briefingPayload(briefing: Briefing) -> dict[str, Any]:
    """The crew's briefing, as it reads it."""
    return {
        "unit": unitPayload(briefing.unit),
        **verdictsPayload(briefing.verdicts),
        "diagnosis": diagnosisPayload(briefing.diagnosis),
        "ledger": [asdict(line) for line in briefing.ledger],
        "answers": [asdict(answer) for answer in briefing.answers],
        "rejected": gatePayload(briefing.rejected) if briefing.rejected is not None else None,
    }
