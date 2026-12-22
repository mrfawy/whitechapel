from dataclasses import dataclass
from pathlib import Path

from whitechapel.research.contracts import codec
from whitechapel.research.contracts.decision import Decision
from whitechapel.research.contracts.message_kind import MessageKind
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.verdict import Verdict
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.store.study_store import StudyStore


@dataclass(frozen=True)
class NoteReporter:
    """The note a person reads after each unit (doc/universal-trainer.md, "What
    a person sees"), beside the framework's reports: did a population get
    better, what was found, the decision, the questions waiting, the ideas
    tried. Written to the study's notes/ folder."""

    config: ResearchConfig
    store: StudyStore

    def note(self, unit: Unit) -> Path:
        payloads = {m.kind: self.store.payloadOf(m) for m in self.store.messagesOf(unit)}  # the last of each kind
        lines = [f"{unit.label} done", "", "Did a population get better?"]
        lines += [_verdictLine(v) for v in codec.verdictsOf(payloads[MessageKind.verdict])]
        lines += ["", "What it found"] + [f"  {f}" for f in codec.diagnosisOf(payloads[MessageKind.diagnosis]).findings]
        lines += ["", "Decision", *_decisionLines(codec.decisionOf(payloads[MessageKind.decision]))]
        lines += ["", *self._waiting(), "", self._tried(), *self._probes(unit)]
        path = self.config.folder / "notes" / f"{unit.league}-{unit.kind.value}-{unit.number}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return path

    def _waiting(self) -> list[str]:
        open_ = self.store.questions(openOnly=True)
        lines = [f"Waiting for you ({len(open_)}): make research-answer QUESTION=<id> TEXT=<answer>"]
        return lines + [f"  [{q.id}] {q.text}\n      without an answer: {q.default}" for q in open_]

    def _probes(self, unit: Unit) -> list[str]:
        """The custom probes made after this unit, for the framework to consider taking in."""
        made = [p for p in self.store.probes() if p.madeAfter == unit.label]
        if not made:
            return []
        return ["", f"Custom probes made ({len(made)}): the framework may take them in"] + [
            f"  {p.name} ({p.path} at {p.commit[:8]}): {p.question}\n      found: {p.finding}" for p in made
        ]

    def _tried(self) -> str:
        ledger = self.store.ledger()
        counts = {status: sum(1 for line in ledger if line.status == status) for status in ("kept", "discarded")}
        testing = sum(1 for line in ledger if line.status == "testing")
        return (
            f"Ideas tried: {len(ledger)} · kept {counts['kept']} · discarded {counts['discarded']} · testing {testing}"
        )


def _verdictLine(v: Verdict) -> str:
    before = f"{v.bestSoFar:.0%}" if v.bestSoFar is not None else "none yet"
    return f"  {v.population}: {v.score:.0%} ± {v.noise:.0%}; best so far {before}  → {v.result.value}"


def _decisionLines(d: Decision) -> list[str]:
    lines = [f"  judged:   {d.judged.value}" + ("  (the safe default: the crew gave no answer)" if d.default else "")]
    lines.append(f"  next:     {d.next.label if d.next else 'stop this line'}")
    lines += [f"  {s.status}: {s.commit}, because {s.why}" for s in d.settled]
    if d.change is None:
        return [*lines, "  change:   none, the next unit runs unchanged"]
    c = d.change
    return [*lines, f"  change:   {c.commit}: {c.hypothesis}", f"  expects:  {c.expects}",
            f"  the crew settles it after {c.judgedAfter} units"]  # fmt: skip
