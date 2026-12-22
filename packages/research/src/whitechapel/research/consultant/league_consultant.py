from collections.abc import Callable
from dataclasses import dataclass

from whitechapel.core.game import Game
from whitechapel.core.population import populationsOf
from whitechapel.research.contracts.ledger_line import LedgerLine
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.store.probe_record import ProbeRecord
from whitechapel.research.store.study_store import StudyStore
from whitechapel.research.study_game import leagueFolder, roundsOf
from whitechapel.train import paths
from whitechapel.train.imitation.round_record import RoundRecord
from whitechapel.train.league.progress import summary
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.standings import standings


@dataclass(frozen=True)
class LeagueConsultant:
    """Answers questions about the study's league, so nothing else reads its
    storage (doc/universal-trainer.md, "Consultant"): fixed queries by name,
    which the agents run as a command (python -m whitechapel.research.consultant
    <query>) and compose for anything else."""

    config: ResearchConfig
    game: Game

    def queries(self) -> dict[str, Callable[[], str]]:
        return {
            "standings": self.standings,
            "summary": self.summary,
            "runs": self.runs,
            "warmup": self.warmUp,
            "ledger": self.ledger,
            "probes": self.probes,
        }

    def ask(self, question: str) -> str:
        """A query's answer; the queries there are, for any other question."""
        query = self.queries().get(question.strip())
        return query() if query is not None else f"ask one of: {', '.join(self.queries())}"

    def standings(self) -> str:
        """Every player, best first per population, and the deployment picks."""
        if not paths.registryPath(leagueFolder(self.config)).exists():
            return f"league {self.config.league} has no records yet"
        with Registry(paths.registryPath(leagueFolder(self.config))) as registry:
            return standings(registry, populationsOf(self.game))

    def summary(self) -> str:
        """Is the league still learning: each population's mains against their fixed pool, and the verdict."""
        if not paths.registryPath(leagueFolder(self.config)).exists():
            return f"league {self.config.league} has no records yet"
        with Registry(paths.registryPath(leagueFolder(self.config))) as registry:
            return summary(self.game, registry)

    def runs(self) -> str:
        """The runs' diagnoses (doc/diagnostics.md says how to read them)."""
        report = leagueFolder(self.config) / "report" / "runs.txt"
        return report.read_text() if report.exists() else "no runs diagnosed yet: run the league's --diagnose first"

    def warmUp(self) -> str:
        """Each population's finished warm-up rounds: their held-out agreement with the teacher."""
        lines = [
            _roundLine(players.name, r) for players in populationsOf(self.game) for r in roundsOf(self.config, players)
        ]
        return "\n".join(lines) or "no warm-up round in progress"

    def ledger(self) -> str:
        """Every change tried, with its status."""
        with StudyStore(self.config.storePath) as store:
            lines = [_ledgerLine(line) for line in store.ledger()]
        return "\n".join(lines) or "nothing tried yet"

    def probes(self) -> str:
        """The custom probes the crew made, with what each found."""
        with StudyStore(self.config.storePath) as store:
            lines = [_probeLine(p) for p in store.probes()]
        return "\n".join(lines) or "no custom probe made yet"


def _probeLine(p: ProbeRecord) -> str:
    return f"{p.name} ({p.path} at {p.commit[:8]}, after {p.madeAfter}): {p.question}; found: {p.finding}"


def _roundLine(population: str, r: RoundRecord) -> str:
    agrees = f"agrees {r.agreement.value:.1%} ± {r.agreement.margin:.1%} on {r.held} held-out decisions"
    return f"{population} round {r.number}: {agrees}, {r.epochs} epochs, {r.decisions} decisions recorded"


def _ledgerLine(line: LedgerLine) -> str:
    status = line.status + (", provisional" if line.provisional else "")
    return (
        f"{line.commit} [{status}] after {line.decidedAfter}: {line.hypothesis}; expects {line.expects}; "
        f"judged after {line.judgedAfter} units" + (f"; judged by: {line.judgement}" if line.judgement else "")
    )
