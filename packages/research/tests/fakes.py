"""Stand-ins for every component of the research loop: scripted, recording their calls."""

from dataclasses import dataclass, field
from pathlib import Path

from whitechapel.research.agent.agent_error import AgentError
from whitechapel.research.components import Components
from whitechapel.research.contracts.applied import Applied
from whitechapel.research.contracts.briefing import Briefing
from whitechapel.research.contracts.decision import Decision
from whitechapel.research.contracts.diagnosis import Diagnosis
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
    """Scripted verdicts; `picks` the players a change must beat, `changeVerdicts`
    what a change's trial says (each change judged is recorded with its picks)."""

    verdicts: tuple[Verdict, ...] = (Verdict.judged("player", 0.5, None, 0.05),)
    calls: list[Unit] = field(default_factory=list)
    picks: dict[str, str] = field(default_factory=dict)
    changeVerdicts: tuple[Verdict, ...] = ()
    judgedChanges: list[dict[str, str]] = field(default_factory=list)

    def evaluate(self, unit: Unit) -> tuple[Verdict, ...]:
        self.calls.append(unit)
        return self.verdicts

    def standing(self) -> dict[str, str]:
        return dict(self.picks)

    def judgeChange(self, before: dict[str, str], seed: int) -> tuple[Verdict, ...]:
        self.judgedChanges.append(before)
        return self.changeVerdicts


@dataclass
class FakeDiagnostician:
    findings: tuple[str, ...] = ("runs move little",)

    def diagnose(self, unit: Unit) -> Diagnosis:
        return Diagnosis(self.findings, None)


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
    trainer: FakeTrainer

    def apply(self, unit: Unit, commit: str) -> Applied:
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
    diagnostician: FakeDiagnostician
    crew: FakeCrew
    gate: FakeGate
    reporter: FakeReporter
    waits: Waits

    @classmethod
    def made(cls, folder: Path) -> "Parts":
        return cls(FakeTrainer(), FakeEvaluator(), FakeDiagnostician(), FakeCrew(), FakeGate(), FakeReporter(folder),
                   Waits())  # fmt: skip

    def components(self) -> Components:
        return Components(
            self.trainer, self.evaluator, self.diagnostician, self.crew, self.gate, FakeApplier(self.trainer),
            self.reporter, lambda: HEAD, self.waits,
        )  # fmt: skip
