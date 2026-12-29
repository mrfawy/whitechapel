import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import tomli_w

from thoth.agents.paths import portable
from thoth.core.seats import populationOf, populations
from thoth.core.side import Side
from thoth.research.best_member import BestMember
from thoth.research.chart_point import ChartPoint
from thoth.research.experiment_space import ExperimentSpace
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
CONFIGS = "configs"  # in a study's report/: each done job's config as it ran
NOT_MEASURED = "not measured"


@dataclass(frozen=True)
class StudyReport:
    """A study's progress as the queue and the benchmark keep it, for the
    person who watches it: every done job's agents in the order their jobs
    ended, numbered so (from 1), each with its rating (from all its games in the benchmark's table:
    how strong it is, comparable across the whole study) and its score
    against the latest version's mix if it was measured against it (whether
    it beats everything kept so far), the best against the mix, the jobs that
    failed, run or wait, and the benchmark's versions; what each job does and
    changed from the job it started from, and each population's best agent,
    the benchmark's best member (the hardest to beat), with the path to it from
    the baseline (experiment_space.py); and a plot per population of the
    ratings, the best member starred, and the latest mix by job number. It
    reads; it measures nothing: an agent never benchmarked shows as not measured.

    An agent is the study's when one of its done jobs made it: a job's own
    agents, and every member a promotion added from a job (the job its
    version's source names: a league's runs, as much as its picks); `madeBy`
    holds each, by its name in the benchmark, with its job's label."""

    study: Study
    mix: ActiveMix
    ratings: Ratings
    agents: tuple[MeasuredAgent, ...]
    versions: tuple[BenchmarkVersion, ...]
    space: ExperimentSpace
    madeBy: dict[str, str]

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
            versions = tuple(store.versions())
            madeBy = madeByJobs(agents, versions)
            space = ExperimentSpace.of(study.setup, agents, jobNumbers(agents), madeBy)
            return cls(study, ruler.mix, ratings, agents, versions, space, madeBy)

    def text(self) -> str:
        """The report in words."""
        sections = [self.heading(), self.budgets(), self.table(), self.bestAgents(), self.best(), self.others()]
        sections.append(self.promoted())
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
            "type",
            "decisions",
            "agent (in the study)",
            "rating",
            f"on version {self.mix.version}",
        ]
        numbers = self.numbers()
        rows = [header] + [self.row(agent, numbers[agent.job.label]) for agent in self.agents]
        return "\n".join(aligned(rows))

    def row(self, measured: MeasuredAgent, number: int) -> list[str]:
        job = measured.job
        member = f" (member from version {measured.joined})" if measured.member else ""
        return [
            str(number),
            f"{measured.ended:%m-%d %H:%M}",
            job.label,
            self.space.steps[job.label].method,
            f"{job.decisions or 0:,}",
            f"{measured.side.value} {self.study.setup.inStudy(measured.agent)}{member}",
            _ratingText(measured.rating),
            percent(measured.current.estimate()) if measured.current else NOT_MEASURED,
        ]

    def bestAgents(self) -> str:
        """Each population's best agent: what its network is and how it was trained."""
        lines = []
        for side in populations(self.study.setup.game):
            member = self.bestMember(side)
            lines += self.space.bestLines(side, member) if member is not None else []
        if not lines:
            return ""
        return "\n".join([*lines, f"each job's config as it ran: {portable(self.folder / CONFIGS)}/<job>.toml"])

    def bestMember(self, population: Side) -> BestMember | None:
        """The population's best member in the benchmark's latest version (None: its mix not solved yet)."""
        if not self.mix.solved:
            return None
        best = self.mix.best(population)
        hardest = self.mix.hardest(best)
        return BestMember(
            best.agent,
            self.mix.worstMatch(best),
            hardest.agent if hardest is not None else None,
            self.ratings.rating(best),
        )

    def best(self) -> str:
        """Each population's best agent against the mix now, among those measured against it."""
        lines = []
        for side in populations(self.study.setup.game):
            onMix = [agent for agent in self.agents if agent.side == side and agent.current is not None]
            if onMix:
                top = max(onMix, key=_mixValue)
                lines.append(f"{side.value}'s best against the mix now: {top.agent} ({top.job.label}), {_mixText(top)}")
        return "\n".join(lines)

    def others(self) -> str:
        """The jobs that failed, run and wait."""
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
        return jobNumbers(self.agents)

    def chart(self, population: Side) -> StudyChart:
        """What the population's progress plot shows, by job number."""
        numbers = self.numbers()
        agents = [agent for agent in self.agents if agent.side == population]
        jobOf = {agent: numbers[label] for agent, label in self.madeBy.items()}
        rated = [(agent, point) for agent in agents if (point := _pointOf(agent, numbers)) is not None]
        members = tuple(self.memberPoints(population, jobOf))
        return StudyChart(
            jobs=len(numbers),
            members=members,
            tried=tuple(point for agent, point in rated if not agent.member),
            promotions=tuple((version.number, self.promotionAt(version, numbers)) for version in self.versions[1:]),
            best=self.bestPoint(population, members),
            mixVersion=self.mix.version,
            mix=self.shares(population, jobOf),
        )

    def bestPoint(self, population: Side, members: tuple[ChartPoint, ...]) -> ChartPoint | None:
        """The best member on the plot, named by its job if the study made it (None: no mix solved yet, or unrated)."""
        member = self.bestMember(population)
        if member is None:
            return None
        point = next((point for point in members if point.name == member.agent), None)
        label = self.madeBy.get(member.agent)
        return replace(point, name=label) if point is not None and label is not None else point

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

    @property
    def folder(self) -> Path:
        return self.study.setup.folder / REPORT

    def write(self) -> list[Path]:
        """The report in the study's report/ folder: summary.txt, each
        population's plot (<side>_progress.png), and each done job's config
        as it ran (configs/<job>.toml); their paths."""
        self.folder.mkdir(parents=True, exist_ok=True)
        summary = self.folder / SUMMARY
        summary.write_text(self.text())
        written = [summary]
        for side in populations(self.study.setup.game):
            path = self.folder / f"{side.value}_progress.png"
            progressFigure(side, self.chart(side)).savefig(path, dpi=120)
            written.append(path)
        return written + self.writeConfigs()

    def writeConfigs(self) -> list[Path]:
        """Each done job's config as it ran, as a config file of its kind; their paths."""
        folder = self.folder / CONFIGS
        folder.mkdir(exist_ok=True)
        jobs = {agent.job.label: agent.job for agent in self.agents}
        for label, job in jobs.items():
            (folder / f"{label}.toml").write_text(tomli_w.dumps(job.table))
        return [folder / f"{label}.toml" for label in jobs]


def jobNumbers(agents: Sequence[MeasuredAgent]) -> dict[str, int]:
    """Each done job's number, by its label, in the order the jobs ended (as their agents are), from 1."""
    labels = dict.fromkeys(agent.job.label for agent in agents)
    return {label: number for number, label in enumerate(labels, start=1)}


def madeByJobs(agents: Sequence[MeasuredAgent], versions: Sequence[BenchmarkVersion]) -> dict[str, str]:
    """Each agent the study's done jobs made, by its name in the benchmark, with
    its job's label: the jobs' own agents, and the members each promotion
    added from one of them (its version's source names the job)."""
    own = {specName(agent.agent): agent.job.label for agent in agents}
    promoted: dict[str, str] = {}
    for version in versions:
        if version.source is not None and version.source in own.values():
            promoted |= dict.fromkeys(_added(version), version.source)
    return promoted | own  # a job's own agent is its, whatever a promotion's source says


def _added(version: BenchmarkVersion) -> list[str]:
    """The agents a version added, of every population."""
    return list(itertools.chain.from_iterable(version.agentsOf(population) for population in version.added))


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


def _jobLine(state: JobState, job: Job) -> str:
    return f"{state.value}: {job.label}"


def _endedAt(job: Job) -> datetime:
    return job.finished or job.added


def _ratingText(rating: Estimate | None) -> str:
    return f"{rating.value:.0f} ±{rating.margin:.0f}" if rating is not None else NOT_MEASURED


def _mixValue(agent: MeasuredAgent) -> float:
    return agent.current.estimate().value if agent.current is not None else 0.0


def _mixText(agent: MeasuredAgent) -> str:
    return percent(agent.current.estimate()) if agent.current is not None else NOT_MEASURED


def _versionLine(version: BenchmarkVersion) -> str:
    added = "; ".join(
        f"{side}: {', '.join(version.agentsOf(side))}" for side in version.added if version.agentsOf(side)
    )
    return f"  version {version.number}, {version.created:%Y-%m-%d %H:%M}: added {added or 'none'}"
