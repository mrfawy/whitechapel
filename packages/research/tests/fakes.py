"""Stand-ins for every component of the research loop: scripted, recording their calls."""

from dataclasses import dataclass, field
from pathlib import Path

from whitechapel.research.agent.agent_error import AgentError
from whitechapel.research.components import Components
from whitechapel.research.contracts.applied import Applied
from whitechapel.research.contracts.briefing import Briefing
from whitechapel.research.contracts.decision import Decision
from whitechapel.research.contracts.gate_result import GateResult
from whitechapel.research.contracts.trainer_state import TrainerState
from whitechapel.research.contracts.trainer_status import TrainerStatus
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.verdict import Verdict

HEAD = "head000"


@dataclass
class FakeTrainer:
    """Each unit's statuses in turn (the last one repeats); done by default."""

    statuses: list[TrainerStatus] = field(default_factory=list)
    started: list[tuple[Unit, str]] = field(default_factory=list)

    def start(self, unit: Unit, commit: str) -> None:
        self.started.append((unit, commit))

    def status(self, unit: Unit) -> TrainerStatus:
        if not self.statuses:
            return TrainerStatus(TrainerState.done)
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def recordedCommit(self, unit: Unit) -> str | None:
        return next((commit for u, commit in reversed(self.started) if u == unit), None)


@dataclass
class FakeEvaluator:
    verdicts: tuple[Verdict, ...] = (Verdict.judged("player", 0.5, None, 0.05),)
    calls: list[Unit] = field(default_factory=list)

    def evaluate(self, unit: Unit) -> tuple[Verdict, ...]:
        self.calls.append(unit)
        return self.verdicts


@dataclass
class FakeCrew:
    """Its decisions in turn; an AgentError where one is, as an agent past its deadline."""

    decisions: list[Decision | AgentError] = field(default_factory=list)
    briefings: list[Briefing] = field(default_factory=list)

    def decide(self, briefing: Briefing) -> Decision:
        self.briefings.append(briefing)
        decision = self.decisions.pop(0)
        if isinstance(decision, AgentError):
            raise decision
        return decision


@dataclass
class FakeGate:
    """Accepts every commit but those in `rejects`, with their reasons."""

    rejects: dict[str, str] = field(default_factory=dict)
    checked: list[str] = field(default_factory=list)

    def check(self, commit: str) -> GateResult:
        self.checked.append(commit)
        return GateResult(commit, commit not in self.rejects, self.rejects.get(commit, ""))


@dataclass
class FakeApplier:
    """Starts the unit at the commit; records the discarded changes it was told to revert."""

    trainer: FakeTrainer
    reverted: list[tuple[str, ...]] = field(default_factory=list)

    def apply(self, unit: Unit, commit: str, discarded: tuple[str, ...] = ()) -> Applied:
        self.reverted.append(discarded)
        self.trainer.start(unit, commit)
        return Applied(unit, commit)


@dataclass
class FakeReporter:
    folder: Path
    notes: list[Unit] = field(default_factory=list)

    def note(self, unit: Unit) -> Path:
        self.notes.append(unit)
        return self.folder / f"{unit.kind.value}-{unit.number}.txt"


@dataclass
class Waits:
    seconds: list[float] = field(default_factory=list)

    def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


@dataclass
class Parts:
    """Every stand-in, and the Components the orchestrator takes."""

    trainer: FakeTrainer
    evaluator: FakeEvaluator
    crew: FakeCrew
    gate: FakeGate
    reporter: FakeReporter
    waits: Waits
    applier: FakeApplier

    @classmethod
    def made(cls, folder: Path) -> "Parts":
        trainer = FakeTrainer()
        return cls(trainer, FakeEvaluator(), FakeCrew(), FakeGate(), FakeReporter(folder), Waits(),
                   FakeApplier(trainer))  # fmt: skip

    def components(self) -> Components:
        return Components(
            self.trainer, self.evaluator, self.crew, self.gate, self.applier,
            self.reporter, lambda: HEAD, self.waits,
        )  # fmt: skip
