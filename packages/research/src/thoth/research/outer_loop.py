import logging
from dataclasses import dataclass

from thoth.core.seats import populations
from thoth.research.league_recipe import leagueTable
from thoth.research.models import JobKind, JobState
from thoth.research.study import Study
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.promotion_rules import PromotionRules
from thoth.train.benchmark.proposal import Proposal

log = logging.getLogger(__name__)

PROPOSAL = "proposal.txt"  # in a study's folder: the outer loop's latest proposal of a promotion
LEAGUE_LABEL = "league-{number}"  # the leagues the outer loop adds, numbered


@dataclass(frozen=True)
class OuterLoop:
    """What follows a judged job, by the harness's rules, with no judgment of
    its own: a league added to the queue once a population has gone
    `league.after` attempts without progress (none kept, no league's pick
    since its last kept one), its sides from the kept bests (league_recipe.py),
    while no league is waiting or running and every population has a kept
    best; and, once a population's kept best scores above `promoteAt`, a
    promotion of the benchmark proposed (PromotionRules), written to the
    study's proposal.txt for a person to approve: the loop never writes a
    benchmark."""

    study: Study
    ruler: BenchmarkRuler

    def afterJob(self) -> None:
        """The league and the proposal the log now calls for (a proposal no
        longer due: its file goes)."""
        self.addLeagueIfDue()
        proposal, path = self.proposal(), self.study.setup.folder / PROPOSAL
        if not proposal.due:
            path.unlink(missing_ok=True)
            return
        path.write_text(proposal.text() + "\n")
        log.info(f"a promotion of the benchmark is proposed ({path}):\n{proposal.text()}")

    def addLeagueIfDue(self) -> str | None:
        """The league the outer loop adds, if one is due; its label."""
        stale = self.stalePopulations()
        if not stale or self.leagueQueued():
            return None
        sides = populations(self.study.setup.game)
        keptBest = {side.value: self.study.log.keptBest(side.value) for side in sides}
        missing = [side for side, best in keptBest.items() if best is None]
        if missing:
            log.info(f"a league is due for {', '.join(stale)}, but {', '.join(missing)} has no kept best yet")
            return None
        label = self.nextLeagueLabel()
        table = leagueTable(self.study.setup, label, {side: best for side, best in keptBest.items() if best})
        after = self.study.setup.harness.league.after
        change = f"the outer loop: {', '.join(stale)} not improved in {after} attempts"
        self.study.add(table, change=change)
        log.info(f"{change}: league {label} added")
        return label

    def stalePopulations(self) -> list[str]:
        """The populations that have gone the harness's attempts without progress."""
        after = self.study.setup.harness.league.after
        sides = populations(self.study.setup.game)
        return [side.value for side in sides if len(self.study.log.sinceProgress(side.value)) >= after]

    def leagueQueued(self) -> bool:
        """Whether a league job is waiting or running."""
        active = (JobState.waiting, JobState.running)
        return any(job.kind == JobKind.league and job.state in active for job in self.study.queue.jobs())

    def nextLeagueLabel(self) -> str:
        """The first league label the queue hasn't got."""
        number = 1
        while self.study.queue.find(LEAGUE_LABEL.format(number=number)) is not None:
            number += 1
        return LEAGUE_LABEL.format(number=number)

    def proposal(self) -> Proposal:
        """The promotion the harness's rules propose from the log: each
        population's kept agents and every agent measured on the version."""
        version = self.ruler.benchmark.version
        kept: dict[str, list[str]] = {}
        measured: dict[str, list[str]] = {}
        for attempt in self.study.log.attempts():
            if attempt.kept:
                kept.setdefault(attempt.population, []).append(attempt.agent)
            if attempt.version == version:
                measured.setdefault(attempt.population, []).append(attempt.agent)
        return PromotionRules(self.ruler, self.study.setup.harness.promoteAt).proposal(kept, measured)
