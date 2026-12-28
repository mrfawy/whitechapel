import math
from collections.abc import Sequence
from dataclasses import dataclass

from thoth.agents.checkpoint import Checkpoint
from thoth.core.side import Side
from thoth.research.best_member import BestMember
from thoth.research.config_words import ConfigWords
from thoth.research.job_example import JobExample
from thoth.research.job_lineage import JobLineage
from thoth.research.job_step import JobStep
from thoth.research.measured_agent import MeasuredAgent
from thoth.research.models import JobKind
from thoth.research.study_setup import StudySetup
from thoth.telemetry.text_table import aligned
from thoth.train.benchmark.contestant import specName
from thoth.train.estimate import Estimate

MORE_TRAINING = "nothing new: more training"
WITHIN_NOISE = " (within noise)"  # a gain smaller than the noise of the two ratings it is the difference of


@dataclass(frozen=True)
class ExperimentSpace:
    """What worked in a study, from its jobs' configs and the benchmark alone,
    whatever the jobs are named: each done job as a step (what it does, the
    job whose agent it started from, the ideas it added there), and for each
    population its best agent, the benchmark's best member (the hardest to
    beat), what its network is and how it was trained: the steps from the
    baseline (the first job that added no idea to its game's example config)
    to it, each with its rating's gain over the one before."""

    steps: dict[str, JobStep]  # each done job's, by its label, in the order the jobs ended
    agents: tuple[MeasuredAgent, ...]

    @classmethod
    def of(cls, setup: StudySetup, agents: Sequence[MeasuredAgent], numbers: dict[str, int]) -> "ExperimentSpace":
        """The study's done jobs as steps, from the agents they made, numbered as their jobs."""
        made = {specName(agent.agent): agent.job.label for agent in agents}
        lineage = JobLineage(
            setup=setup,
            jobs={agent.job.label: agent.job for agent in agents},
            made=made,
            words=ConfigWords(setup, {spec: f"#{numbers[label]}" for spec, label in made.items()}),
            examples={kind: JobExample.of(setup, kind) for kind in JobKind},
        )
        steps = {label: lineage.step(job, numbers[label]) for label, job in lineage.jobs.items()}
        return cls(steps, tuple(agents))

    def bestLines(self, side: Side, member: BestMember) -> list[str]:
        """The population's best agent, the benchmark's best member: its worst
        match and, when a job of the study made it, its rating, what its
        network is, and how it was trained, a step a job."""
        worst = f"worst match {member.worstMatch:.0%}" + (
            f" vs {self.nameOf(member.hardest)}" if member.hardest else ""
        )
        best = self.agentOf(member.agent, side)
        if best is None:
            return [f"{side.value}'s best agent: {member.agent}, not made by the study's jobs; {worst}"]
        step = self.steps[best.job.label]
        rows, previous = [], None
        for place, label in enumerate(self.pathTo(best.job.label)):
            rating = self.ratingOf(label, side)
            rows.append(self.stepRow(place, label, rating, previous))
            previous = rating
        return [
            f"{side.value}'s best agent: #{step.number} {step.label}, rating {_ratingText(best.rating)}, {worst}",
            f"  what it is: its network, {Checkpoint.load(best.agent).network.name}",
            "  how it was trained, a job a step, each from the agent of the one before:",
            *(f"    {line}" for line in aligned(rows)),
        ]

    def agentOf(self, agent: str, side: Side) -> MeasuredAgent | None:
        """The study's agent of the population by its name in the benchmark (None: no job of the study made it)."""
        return next((made for made in self.agents if made.side == side and specName(made.agent) == agent), None)

    def nameOf(self, agent: str) -> str:
        """An agent as the report names it: its job's number and label, or its name in the benchmark."""
        made = next((made for made in self.agents if specName(made.agent) == agent), None)
        return agent if made is None else f"#{self.steps[made.job.label].number} {made.job.label}"

    def pathTo(self, label: str) -> list[str]:
        """The jobs from the baseline (if the study has one) to this one, each started from the one before."""
        path = [label]
        while (parent := self.steps[path[-1]].parent) is not None:
            path.append(parent)
        baseline = self.baseline()
        if baseline is not None and baseline != path[-1]:
            path.append(baseline)
        return path[::-1]

    def baseline(self) -> str | None:
        """The first job that started from scratch and added no idea to its game's example config."""
        return next((step.label for step in self.steps.values() if step.parent is None and not step.ideas), None)

    def stepRow(self, place: int, label: str, rating: Estimate | None, previous: Estimate | None) -> list[str]:
        step = self.steps[label]
        if label == self.baseline():
            return ["baseline", f"#{step.number}", step.method, "", _ratingText(rating), "", "the example config"]
        start = f"from #{self.steps[step.parent].number}" if step.parent is not None else "from scratch"
        ideas = ", ".join(f"{key} = {value}" for key, value in step.ideas.items()) or MORE_TRAINING
        return [f"{place}.", f"#{step.number}", step.method, start, _ratingText(rating), _gain(rating, previous), ideas]

    def ratingOf(self, label: str, side: Side) -> Estimate | None:
        """The rating of the job's agent of the population."""
        return next((agent.rating for agent in self.agents if agent.job.label == label and agent.side == side), None)


def _ratingText(rating: Estimate | None) -> str:
    return f"{rating.value:.0f} ±{rating.margin:.0f}" if rating is not None else "not measured"


def _gain(rating: Estimate | None, previous: Estimate | None) -> str:
    """A step's gain over the one before, marked when the two ratings' noise covers it."""
    if rating is None or previous is None:
        return ""
    gain = rating.value - previous.value
    return f"{gain:+.0f}" + ("" if abs(gain) > math.hypot(rating.margin, previous.margin) else WITHIN_NOISE)
