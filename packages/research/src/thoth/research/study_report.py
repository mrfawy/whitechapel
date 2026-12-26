from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePath

from thoth.agents.paths import portable
from thoth.core.seats import populations
from thoth.core.side import Side
from thoth.research.job_types import JOB_TYPES
from thoth.research.measured_agent import MeasuredAgent
from thoth.research.models import Job, JobState
from thoth.research.study import Study
from thoth.research.study_plots import progressFigure
from thoth.telemetry.text_table import aligned
from thoth.train.benchmark.active_pool import ActivePool
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_log import BenchmarkLog
from thoth.train.benchmark.benchmark_ruler import keptScores
from thoth.train.benchmark.benchmark_score import BenchmarkScore, percent
from thoth.train.benchmark.promotion import Promotion

REPORT = "report"  # in a study's folder: its report
SUMMARY = "summary.txt"
NOT_MEASURED = "not measured"


@dataclass(frozen=True)
class StudyReport:
    """A study's progress as the queue and the benchmark keep it, for the
    person who watches it: every done job's agents in the order their jobs
    ended, each with its score on the anchors (which never change, so it
    compares across the whole study) and on the active pool if it was
    measured there, the best agent of each population on each, the jobs that
    failed, run or wait, and the benchmark's promotions; and a plot of each
    population's scores over time. It reads; it measures nothing: an agent
    never benchmarked shows as not measured."""

    study: Study
    pool: ActivePool
    agents: tuple[MeasuredAgent, ...]
    promotions: tuple[Promotion, ...]

    @classmethod
    def of(cls, study: Study) -> "StudyReport":
        """The study's report as its queue and its game's benchmark are now."""
        game = study.setup.game
        pool = ActivePool.of(Benchmark.load(game))
        done = sorted((job for job in study.queue.jobs() if job.state == JobState.done), key=_endedAt)
        agents = tuple(
            cls.measured(study, pool, job, side, agent)
            for job in done
            for side, agent in JOB_TYPES[job.kind].agents(study.setup, job)
        )
        return cls(study, pool, agents, tuple(BenchmarkLog(game.name).promotions()))

    @staticmethod
    def measured(study: Study, pool: ActivePool, job: Job, side: Side, agent: str) -> MeasuredAgent:
        """A job's agent with the scores the benchmark kept of it."""
        game = study.setup.game
        scores = keptScores(game.name, agent, side)
        current = pool.fingerprint(game, side)
        onPool = next((score for score in scores if score.pool == current), None)
        return MeasuredAgent(job, side, agent, scores[-1] if scores else None, onPool)

    def text(self) -> str:
        """The report in words."""
        sections = [self.heading(), self.table(), self.best(), self.others(), self.promoted()]
        return "\n\n".join(section for section in sections if section) + "\n"

    def heading(self) -> str:
        """The study, what it spent, its jobs by state, and the pool now."""
        jobs = self.study.queue.jobs()
        states = ", ".join(f"{sum(job.state == state for job in jobs)} {state.value}" for state in JobState)
        game = self.study.setup.game
        lines = [
            f"{game.name}'s study, {datetime.now():%Y-%m-%d %H:%M}: {self.study.queue.spent():,} decisions spent; "
            f"{len(jobs)} jobs: {states}",
            f"the benchmark's pool now (log record {self.pool.logRecord}):",
        ]
        for side in populations(game):
            members = ", ".join(member.label for member in self.pool.members(game, side))
            lines.append(f"  {side.value}: {members}")
        return "\n".join(lines)

    def table(self) -> str:
        """Every done job's agents, in the order the jobs ended, with both scores and the job's hypothesis."""
        if not self.agents:
            return "no job done yet"
        pool = f"pool {self.pool.logRecord}"
        header = ["ended", "job", "kind", "decisions", "agent (in the study)", "anchors", pool, "it tried"]
        rows = [header] + [self.row(agent) for agent in self.agents]
        return "\n".join(aligned(rows))

    def row(self, measured: MeasuredAgent) -> list[str]:
        job = measured.job
        return [
            f"{measured.ended:%m-%d %H:%M}",
            job.label,
            job.kind.value,
            f"{job.decisions or 0:,}",
            f"{measured.side.value} {self.inStudy(measured.agent)}",
            _scoreText(measured.latest, anchorsOnly=True),
            _scoreText(measured.current, anchorsOnly=False),
            job.description or "",
        ]

    def inStudy(self, agent: str) -> str:
        """An agent's path within the study's folder, if it is in it."""
        path, folder = PurePath(agent), PurePath(portable(self.study.setup.folder))
        return str(path.relative_to(folder)) if path.is_relative_to(folder) else agent

    def best(self) -> str:
        """Each population's best agent on the pool now and on the anchors, among those measured."""
        lines = []
        for side in populations(self.study.setup.game):
            agents = [agent for agent in self.agents if agent.side == side]
            onPool = [agent for agent in agents if agent.current is not None]
            onAnchors = [agent for agent in agents if agent.latest is not None]
            if onPool:
                top = max(onPool, key=_poolValue)
                lines.append(f"{side.value}'s best on the pool now: {top.agent} ({top.job.label}), {_poolText(top)}")
            if onAnchors:
                top = max(onAnchors, key=_anchorsValue)
                lines.append(f"{side.value}'s best on the anchors: {top.agent} ({top.job.label}), {_anchorsText(top)}")
        return "\n".join(lines)

    def others(self) -> str:
        """The jobs that failed, run and wait, with what they try."""
        lines = []
        for state in (JobState.failed, JobState.running, JobState.waiting):
            jobs = [job for job in self.study.queue.board() if job.state == state]
            lines += [_jobLine(state, job) for job in jobs]
        return "\n".join(lines)

    def promoted(self) -> str:
        """The benchmark's promotions, oldest first."""
        lines = [_promotionLine(place, promotion) for place, promotion in enumerate(self.promotions, start=1)]
        return "\n".join(["promotions:", *lines]) if lines else "no promotion yet: the pool is the anchors alone"

    def write(self) -> list[Path]:
        """The report in the study's report/ folder: summary.txt, and each
        population's plot (<side>_progress.png); their paths."""
        folder = self.study.setup.folder / REPORT
        folder.mkdir(parents=True, exist_ok=True)
        summary = folder / SUMMARY
        summary.write_text(self.text())
        written = [summary]
        for side in populations(self.study.setup.game):
            path = folder / f"{side.value}_progress.png"
            agents = [agent for agent in self.agents if agent.side == side]
            progressFigure(side, agents, self.promotions, self.pool.logRecord).savefig(path, dpi=120)
            written.append(path)
        return written


def _jobLine(state: JobState, job: Job) -> str:
    return f"{state.value}: {job.label}" + (f": {job.description}" if job.description else "")


def _endedAt(job: Job) -> datetime:
    return job.finished or job.added


def _scoreText(score: BenchmarkScore | None, *, anchorsOnly: bool) -> str:
    if score is None:
        return NOT_MEASURED
    return percent(score.anchorsEstimate() if anchorsOnly else score.estimate())


def _poolValue(agent: MeasuredAgent) -> float:
    return agent.current.estimate().value if agent.current is not None else 0.0


def _anchorsValue(agent: MeasuredAgent) -> float:
    return agent.latest.anchorsEstimate().value if agent.latest is not None else 0.0


def _poolText(agent: MeasuredAgent) -> str:
    return _scoreText(agent.current, anchorsOnly=False)


def _anchorsText(agent: MeasuredAgent) -> str:
    return _scoreText(agent.latest, anchorsOnly=True)


def _promotionLine(place: int, promotion: Promotion) -> str:
    source = f", from {promotion.source}" if promotion.source else ""
    pools = "; ".join(
        f"{side}: {', '.join(challenger.agent for challenger in chosen) or 'none'}"
        for side, chosen in promotion.challengers.items()
    )
    return f"  record {place}, {promotion.when:%Y-%m-%d %H:%M}{source}: challengers {pools}"
