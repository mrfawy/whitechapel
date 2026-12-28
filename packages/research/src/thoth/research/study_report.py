from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePath

from thoth.agents.paths import portable
from thoth.core.seats import populationOf, populations
from thoth.core.side import Side
from thoth.research.chart_point import ChartPoint
from thoth.research.growth import Growth
from thoth.research.job_types import JOB_TYPES, constraintsOf
from thoth.research.measured_agent import MeasuredAgent
from thoth.research.models import Job, JobKind, JobState
from thoth.research.study import Study
from thoth.research.study_chart import StudyChart
from thoth.research.study_plots import progressFigure
from thoth.telemetry.text_table import aligned
from thoth.train.benchmark.active_mix import ActiveMix
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import percent
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.benchmark_version import BenchmarkVersion
from thoth.train.benchmark.contestant import Contestant, specName
from thoth.train.benchmark.ratings import Ratings
from thoth.train.estimate import Estimate

Shares = tuple[tuple[int, float], ...]  # job numbers and their share of a mix

REPORT = "report"  # in a study's folder: its report
SUMMARY = "summary.txt"
NOT_MEASURED = "not measured"


@dataclass(frozen=True)
class StudyReport:
    """A study's progress as the queue and the benchmark keep it, for the
    person who watches it: every done job's agents in the order their jobs
    ended, numbered so (from 1), each with its rating (from all its games in the benchmark's table:
    how strong it is, comparable across the whole study) and its score
    against the latest version's mix if it was measured against it (whether
    it beats everything kept so far), each population's best by each, the
    jobs that failed, run or wait, and the benchmark's versions; and a plot
    per population of the ratings and the latest mix by job number. It reads; it measures nothing:
    an agent never benchmarked shows as not measured."""

    study: Study
    mix: ActiveMix
    ratings: Ratings
    agents: tuple[MeasuredAgent, ...]
    versions: tuple[BenchmarkVersion, ...]

    @classmethod
    def of(cls, study: Study) -> "StudyReport":
        """The study's report as its queue and its game's benchmark are now."""
        game = study.setup.game
        done = sorted((job for job in study.queue.jobs() if job.state == JobState.done), key=_endedAt)
        with BenchmarkStore(Benchmark.load(game)) as store:
            ruler, ratings = BenchmarkRuler(game, store), Ratings.of(game, store)
            agents = tuple(
                measured(ruler, ratings, job, side, agent)
                for job in done
                for side, agent in JOB_TYPES[job.kind].agents(study.setup, job)
            )
            return cls(study, ruler.mix, ratings, agents, tuple(store.versions()))

    def text(self) -> str:
        """The report in words."""
        sections = [self.heading(), self.budgets(), self.table(), self.best(), self.others(), self.promoted()]
        return "\n\n".join(section for section in sections if section) + "\n"

    def heading(self) -> str:
        """The study, what it spent, its jobs by state, and the mix now."""
        jobs = self.study.queue.jobs()
        states = ", ".join(f"{sum(job.state == state for job in jobs)} {state.value}" for state in JobState)
        game = self.study.setup.game
        lines = [
            f"{game.name}'s study, {datetime.now():%Y-%m-%d %H:%M}: {self.study.queue.spent():,} decisions spent; "
            f"{len(jobs)} jobs: {states}",
        ]
        if not self.mix.solved:
            return "\n".join([*lines, f"the benchmark's version {self.mix.version}: its mix not solved yet"])
        lines.append(f"the benchmark's mix now (version {self.mix.version}):")
        for side in populations(game):
            weights = ", ".join(f"{agent} {weight:.2f}" for agent, weight in self.mix.weights(side).items() if weight)
            lines.append(f"  {side.value}: {weights}")
        return "\n".join(lines)

    def budgets(self) -> str:
        """Each growing constraint at the study's level, and at the next: what the next promotion earns."""
        level = self.study.level()
        lines = []
        for kind in JobKind:
            lines += [
                _budgetLine(kind, key, growth, level)
                for key, growth in constraintsOf(self.study.setup.game, kind).growths()
            ]
        if not lines:
            return ""
        return "\n".join([f"budgets at version {level} (the next promotion earns the next):", *lines])

    def table(self) -> str:
        """Every done job's agents, in the order the jobs ended, with their rating, score and hypothesis."""
        if not self.agents:
            return "no job done yet"
        header = [
            "#",
            "ended",
            "job",
            "kind",
            "decisions",
            "agent (in the study)",
            "rating",
            f"on version {self.mix.version}",
        ]
        numbers = self.numbers()
        rows = [[*header, "it tried"]] + [self.row(agent, numbers[agent.job.label]) for agent in self.agents]
        return "\n".join(aligned(rows))

    def row(self, measured: MeasuredAgent, number: int) -> list[str]:
        job = measured.job
        member = f" (member from version {measured.joined})" if measured.member else ""
        return [
            str(number),
            f"{measured.ended:%m-%d %H:%M}",
            job.label,
            job.kind.value,
            f"{job.decisions or 0:,}",
            f"{measured.side.value} {self.inStudy(measured.agent)}{member}",
            _ratingText(measured.rating),
            percent(measured.current.estimate()) if measured.current else NOT_MEASURED,
            job.description or "",
        ]

    def inStudy(self, agent: str) -> str:
        """An agent's path within the study's folder, if it is in it."""
        path, folder = PurePath(agent), PurePath(portable(self.study.setup.folder))
        return str(path.relative_to(folder)) if path.is_relative_to(folder) else agent

    def best(self) -> str:
        """Each population's best agent against the mix now and by rating, among those measured."""
        lines = []
        for side in populations(self.study.setup.game):
            agents = [agent for agent in self.agents if agent.side == side]
            onMix = [agent for agent in agents if agent.current is not None]
            rated = [agent for agent in agents if agent.rating is not None]
            if onMix:
                top = max(onMix, key=_mixValue)
                lines.append(f"{side.value}'s best against the mix now: {top.agent} ({top.job.label}), {_mixText(top)}")
            if rated:
                top = max(rated, key=_ratingValue)
                lines.append(f"{side.value}'s highest rating: {top.agent} ({top.job.label}), {_ratingText(top.rating)}")
        return "\n".join(lines)

    def others(self) -> str:
        """The jobs that failed, run and wait, with what they try."""
        lines = []
        for state in (JobState.failed, JobState.running, JobState.waiting):
            jobs = [job for job in self.study.queue.board() if job.state == state]
            lines += [_jobLine(state, job) for job in jobs]
        return "\n".join(lines)

    def promoted(self) -> str:
        """The benchmark's promotions, its versions after the anchors', oldest first."""
        lines = [_versionLine(version) for version in self.versions[1:]]
        return "\n".join(["promotions:", *lines]) if lines else "no promotion yet: the members are the anchors"

    def numbers(self) -> dict[str, int]:
        """Each done job's number, by its label, in the order the jobs ended, from 1."""
        labels = dict.fromkeys(agent.job.label for agent in self.agents)
        return {label: number for number, label in enumerate(labels, start=1)}

    def chart(self, population: Side) -> StudyChart:
        """What the population's progress plot shows, by job number."""
        numbers = self.numbers()
        agents = [agent for agent in self.agents if agent.side == population]
        jobOf = {specName(agent.agent): numbers[agent.job.label] for agent in agents}
        rated = [(agent, point) for agent in agents if (point := _pointOf(agent, numbers)) is not None]
        return StudyChart(
            jobs=len(numbers),
            members=tuple(self.memberPoints(population, jobOf)),
            tried=tuple(point for agent, point in rated if not agent.member),
            promotions=tuple((version.number, self.promotionAt(version, numbers)) for version in self.versions[1:]),
            highest=max((point for _, point in rated), key=_pointValue, default=None),
            mixVersion=self.mix.version,
            mix=self.shares(population, jobOf),
        )

    def memberPoints(self, population: Side, jobOf: dict[str, int]) -> list[ChartPoint]:
        """The population's members, rated, each at its job's number (0: not one of the study's jobs')."""
        points = []
        for version in self.versions:
            for agent in version.agentsOf(population.value):
                rating = self.ratings.rating(Contestant(population.value, agent))
                if rating is not None:
                    points.append(ChartPoint(jobOf.get(agent, 0), rating, agent))
        return points

    def promotionAt(self, version: BenchmarkVersion, numbers: dict[str, int]) -> float:
        """Where a promotion's line goes: after the last job that ended before it."""
        before = [numbers[agent.job.label] for agent in self.agents if agent.ended <= version.created]
        return max(before, default=0) + 0.5

    def shares(self, population: Side, jobOf: dict[str, int]) -> Shares:
        """The latest mix's weights summed by job number (none: not solved yet)."""
        if not self.mix.solved:
            return ()
        byJob: dict[int, float] = {}
        for agent, weight in self.mix.weights(population).items():
            at = jobOf.get(agent, 0)
            byJob[at] = byJob.get(at, 0.0) + weight
        return tuple((at, share) for at, share in sorted(byJob.items()) if share)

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
            progressFigure(side, self.chart(side)).savefig(path, dpi=120)
            written.append(path)
        return written


def measured(ruler: BenchmarkRuler, ratings: Ratings, job: Job, side: Side, agent: str) -> MeasuredAgent:
    """A job's agent with its rating, its score against the latest version's
    mix and the version it joined the members, as the benchmark keeps them."""
    store, population = ruler.store, populationOf(ruler.game, side).value
    contestant = Contestant(population, specName(agent))
    current = ruler.cached(agent, side) if store.latest().solved else None
    joined = [version.number for version in store.versions() if contestant.agent in version.agentsOf(population)]
    return MeasuredAgent(job, side, agent, ratings.rating(contestant), current, joined[0] if joined else None)


def _budgetLine(kind: JobKind, key: str, growth: Growth, level: int) -> str:
    now, after = growth.at(level), growth.at(level + 1)
    later = f"{after:,} at version {level + 1}" if after > now else "at its cap"
    return f"  {kind.value} {key}: {now:,} ({later}; cap {growth.cap:,})"


def _pointOf(agent: MeasuredAgent, numbers: dict[str, int]) -> ChartPoint | None:
    """A study's agent on its plot, named by its job (unrated: None)."""
    if agent.rating is None:
        return None
    return ChartPoint(numbers[agent.job.label], agent.rating, agent.job.label)


def _pointValue(point: ChartPoint) -> float:
    return point.rating.value


def _jobLine(state: JobState, job: Job) -> str:
    return f"{state.value}: {job.label}" + (f": {job.description}" if job.description else "")


def _endedAt(job: Job) -> datetime:
    return job.finished or job.added


def _ratingText(rating: Estimate | None) -> str:
    return f"{rating.value:.0f} ±{rating.margin:.0f}" if rating is not None else NOT_MEASURED


def _mixValue(agent: MeasuredAgent) -> float:
    return agent.current.estimate().value if agent.current is not None else 0.0


def _mixText(agent: MeasuredAgent) -> str:
    return percent(agent.current.estimate()) if agent.current is not None else NOT_MEASURED


def _ratingValue(agent: MeasuredAgent) -> float:
    return agent.rating.value if agent.rating is not None else 0.0


def _versionLine(version: BenchmarkVersion) -> str:
    source = f", from {version.source}" if version.source else ""
    added = "; ".join(
        f"{side}: {', '.join(version.agentsOf(side))}" for side in version.added if version.agentsOf(side)
    )
    return f"  version {version.number}, {version.created:%Y-%m-%d %H:%M}{source}: added {added or 'none'}"
