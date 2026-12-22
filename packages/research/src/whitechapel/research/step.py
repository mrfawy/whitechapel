from enum import Enum


class Step(str, Enum):
    """The orchestrator's next step in a turn (doc/universal-trainer.md, "Where the orchestrator is")."""

    start = "start"  # an empty channel: run the study's first unit
    train = "train"  # a unit is running: poll the trainer
    assess = "assess"  # a unit is done: evaluate and diagnose it
    decide = "decide"  # the crew decides the next unit and its change
    gate = "gate"  # the change passes the gate or goes back to the crew
    report = "report"  # the unit's note
    apply = "apply"  # the next unit starts, at the decision's commit
    stopped = "stopped"  # the line stopped: wait for the human
