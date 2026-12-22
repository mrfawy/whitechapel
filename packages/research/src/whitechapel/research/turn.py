import json

from whitechapel.research.contracts.message_kind import MessageKind
from whitechapel.research.step import Step
from whitechapel.research.store.message import Message


def nextStep(messages: list[Message]) -> Step:
    """The step after the latest unit's messages: the channel is the
    orchestrator's only state, so a restarted orchestrator goes on where it was."""
    if not messages:
        return Step.start
    kinds = [m.kind for m in messages]
    last = kinds[-1]
    if last in (MessageKind.applied, MessageKind.stopped):
        return Step.train if last == MessageKind.applied else Step.stopped
    if MessageKind.verdict not in kinds or MessageKind.diagnosis not in kinds:
        return Step.assess
    return _afterAssessment(messages)


def _afterAssessment(messages: list[Message]) -> Step:
    """Once assessed: decide, gate the change, write the note, then apply."""
    last = messages[-1]
    if last.kind in (MessageKind.verdict, MessageKind.diagnosis):
        return Step.decide
    payload = json.loads(last.payload)
    if last.kind == MessageKind.gateResult:
        return Step.report if payload["accepted"] else Step.decide
    if last.kind == MessageKind.decision:
        return Step.gate if payload["change"] else Step.report
    return Step.apply  # the note is written
