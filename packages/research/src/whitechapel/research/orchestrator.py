import logging
import subprocess
from collections.abc import Callable

from whitechapel.research.agent.agent_error import AgentError
from whitechapel.research.components import Components
from whitechapel.research.contracts import codec
from whitechapel.research.contracts.briefing import Briefing
from whitechapel.research.contracts.decision import Decision
from whitechapel.research.contracts.message_kind import MessageKind
from whitechapel.research.contracts.question import Question
from whitechapel.research.contracts.result import Result
from whitechapel.research.contracts.trainer_state import TrainerState
from whitechapel.research.contracts.trend import Trend
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.step import Step
from whitechapel.research.store.message import Message
from whitechapel.research.store.study_store import StudyStore
from whitechapel.research.turn import nextStep

log = logging.getLogger(__name__)

ORCHESTRATOR = "orchestrator"
MAX_REJECTIONS = 3  # gate rejections in one unit before the safe default
SECONDS = 60.0  # in a minute
CONTRACT_ERRORS = (ValueError, KeyError, TypeError, AgentError)  # an answer that breaks its contract


class Orchestrator:
    """Moves each turn through its fixed steps (doc/universal-trainer.md, "The
    orchestrator"): it calls each component, records its result on the
    channel, and decides nothing itself. Its place is read from the channel, so
    after a crash it goes on where it was. Every step has a safe default, so the
    trainer is never left idle; a trainer that fails stops the line and asks
    the human."""

    def __init__(self, config: ResearchConfig, store: StudyStore, parts: Components):
        self.config, self.store, self.parts = config, store, parts
        self.steps: dict[Step, Callable[[Unit], None]] = {
            Step.train: self._train,
            Step.assess: self._assess,
            Step.decide: self._decide,
            Step.gate: self._gate,
            Step.report: self._report,
            Step.apply: self._apply,
            Step.stopped: self._stopped,
        }

    def run(self, steps: int = 0) -> None:
        """Take `steps` steps (0: forever)."""
        taken = 0
        while steps == 0 or taken < steps:
            self.step()
            taken += 1

    def step(self) -> Step:
        """The next step, taken; returns which it was."""
        unit = self.store.latestUnit()
        step = nextStep(self.store.messagesOf(unit) if unit is not None else [])
        if unit is None:
            self._start()
        else:
            self.steps[step](unit)
        return step

    # ---------- the steps ----------

    def _start(self) -> None:
        """The study's first unit, at the research branch's head."""
        first = Unit(self.config.league, self.config.firstKind, 1)
        self._post(MessageKind.applied, "applier", first, self._applied(first, self.parts.head()))

    def _train(self, unit: Unit) -> None:
        status = self.parts.trainer.status(unit)
        if status.state == TrainerState.running:
            self.parts.wait(self.config.pollMinutes * SECONDS)
        elif status.state == TrainerState.done:
            self._post(MessageKind.unitDone, "trainer", unit, {})
        else:
            self._stop(unit, f"{unit.label} failed: {status.reason}", retry=True)

    def _assess(self, unit: Unit) -> None:
        verdicts = self.parts.evaluator.evaluate(unit)
        self._post(MessageKind.verdict, "evaluator", unit, codec.verdictsPayload(verdicts))

    def _decide(self, unit: Unit) -> None:
        """The crew's decision, asked once more when its answer breaks the
        contract, then the safe default; recorded with its change and questions."""
        decision = self._askCrew(self._briefing(unit)) or self._default(unit)
        self._post(MessageKind.decision, "crew" if not decision.default else ORCHESTRATOR, unit,
                   codec.decisionPayload(decision))  # fmt: skip
        if decision.change is not None:
            self.store.addChange(unit, decision.change, provisional=bool(decision.questions))
        for settled in decision.settled:
            self.store.setStatus(settled.commit, settled.status, settled.why)
        self.store.ask(unit, decision.questions)
        self.store.recordProbes(unit, decision.probes)

    def _gate(self, unit: Unit) -> None:
        decision = self._lastDecision(unit)
        if decision.change is None:
            return
        rejected = sum(1 for m in self._of(unit, MessageKind.gateResult) if not self.store.payloadOf(m)["accepted"])
        if rejected >= MAX_REJECTIONS:
            self._post(MessageKind.decision, ORCHESTRATOR, unit, codec.decisionPayload(self._default(unit)))
            return
        result = self.parts.gate.check(decision.change.commit)
        self._post(MessageKind.gateResult, "gate", unit, codec.gatePayload(result))
        if not result.accepted:
            self.store.setStatus(decision.change.commit, "discarded")

    def _report(self, unit: Unit) -> None:
        self._post(MessageKind.note, "reporter", unit, {"path": str(self.parts.reporter.note(unit))})

    def _apply(self, unit: Unit) -> None:
        """The decision's next unit, at its change's commit (without one, where
        this unit ran), with the changes the crew discarded reverted."""
        decision = self._lastDecision(unit)
        if decision.next is None:
            self._stop(unit, f"the crew stopped the line after {unit.label}", retry=False)
            return
        commit = decision.change.commit if decision.change is not None else self._ranAt(unit)
        discarded = tuple(s.commit for s in decision.settled if s.status == "discarded")
        try:
            applied = self.parts.applier.apply(decision.next, commit, discarded)
        except subprocess.CalledProcessError as e:
            self._stop(unit, f"reverting the discarded changes {', '.join(discarded)} failed: {e.stderr}", retry=False)
            return
        self._post(MessageKind.applied, "applier", decision.next, {"commit": applied.commit})

    def _stopped(self, unit: Unit) -> None:
        """Waits for the human: an answer after the stop resumes the line (a
        failed unit runs again; a stopped line is decided again)."""
        stop = self._of(unit, MessageKind.stopped)[-1]
        if not any(q.answeredAt is not None and q.answeredAt > stop.at for q in self.store.questions()):
            self.parts.wait(self.config.pollMinutes * SECONDS)
            return
        if self.store.payloadOf(stop)["retry"]:
            commit = self.store.payloadOf(self._of(unit, MessageKind.applied)[-1])["commit"]
            self._post(MessageKind.applied, "applier", unit, self._applied(unit, commit))
        else:
            self._decide(unit)

    # ---------- helpers ----------

    def _askCrew(self, briefing: Briefing) -> Decision | None:
        for _ in range(2):  # once more after an answer that breaks the contract
            try:
                return self._checked(self.parts.crew.decide(briefing))
            except CONTRACT_ERRORS as e:
                log.warning(f"the crew's answer broke the contract: {e}")
        return None

    def _checked(self, decision: Decision) -> Decision:
        """The decision, once each change it settles is one on trial."""
        testing = {line.commit for line in self.store.ledger() if line.status == "testing"}
        unknown = [c.commit for c in decision.settled if c.commit not in testing]
        if unknown:
            raise ValueError(f"settles changes not on trial: {', '.join(unknown)}")
        return decision

    def _ranAt(self, unit: Unit) -> str:
        """The commit `unit` ran at."""
        return self.store.payloadOf(self._of(unit, MessageKind.applied)[-1])["commit"]

    def _briefing(self, unit: Unit) -> Briefing:
        messages = self.store.messagesOf(unit)
        verdicts = next(codec.verdictsOf(self.store.payloadOf(m)) for m in messages if m.kind == MessageKind.verdict)
        rejected = [m for m in messages if m.kind == MessageKind.gateResult]
        last = codec.gateOf(self.store.payloadOf(rejected[-1])) if rejected else None
        return Briefing(
            unit, verdicts, tuple(self.store.ledger()), tuple(self.store.answers()),
            last if last is not None and not last.accepted else None,
        )  # fmt: skip

    def _default(self, unit: Unit) -> Decision:
        """The safe default: during a warm-up, the next round while a population
        still gains and the rounds allow, else the first generation; after a
        generation, the next one, unchanged."""
        if unit.kind == UnitKind.generation:
            return Decision(Trend.learning, Unit(unit.league, unit.kind, unit.number + 1), None, (), default=True)
        verdicts = next((codec.verdictsOf(self.store.payloadOf(m)) for m in self._of(unit, MessageKind.verdict)), ())
        gaining = any(v.result == Result.better for v in verdicts) and unit.number < self.config.warmUpRounds
        nextUnit = Unit(unit.league, UnitKind.warmupRound, unit.number + 1) if gaining else Unit(
            unit.league, UnitKind.generation, 1
        )  # fmt: skip
        return Decision(Trend.learning, nextUnit, None, (), default=True)

    def _applied(self, unit: Unit, commit: str) -> dict:
        applied = self.parts.applier.apply(unit, commit)
        return {"commit": applied.commit}

    def _stop(self, unit: Unit, reason: str, *, retry: bool) -> None:
        """The line stops and asks the human; it waits for the answer."""
        log.warning(reason)
        self._post(MessageKind.stopped, ORCHESTRATOR, unit, {"reason": reason, "retry": retry})
        default = "nothing happens until you answer: the line waits"
        self.store.ask(unit, (Question(f"{reason}. What now?", default),))

    def _lastDecision(self, unit: Unit) -> Decision:
        return codec.decisionOf(self.store.payloadOf(self._of(unit, MessageKind.decision)[-1]))

    def _of(self, unit: Unit, kind: MessageKind) -> list[Message]:
        return [m for m in self.store.messagesOf(unit) if m.kind == kind]

    def _post(self, kind: MessageKind, origin: str, unit: Unit, payload: dict) -> None:
        self.store.post(kind, origin, unit, payload)
        log.info(f"{unit.label}: {kind.value} from {origin}")
