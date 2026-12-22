from enum import Enum


class MessageKind(str, Enum):
    """What a message on the channel records: whose result it is and what about.
    Stored by value, so the values never change."""

    unitDone = "unitDone"
    verdict = "verdict"
    diagnosis = "diagnosis"
    decision = "decision"
    gateResult = "gateResult"
    applied = "applied"
    note = "note"
    stopped = "stopped"
