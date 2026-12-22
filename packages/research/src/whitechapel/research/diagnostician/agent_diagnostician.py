import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.research.agent.agent import Agent
from whitechapel.research.agent.agent_job import AgentJob
from whitechapel.research.consultant.league_consultant import LeagueConsultant
from whitechapel.research.contracts.diagnosis import Diagnosis
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.study_game import leagueFolder
from whitechapel.train import paths
from whitechapel.train.league.diagnostics import diagnose, runsReport
from whitechapel.train.league.registry import Registry

INSTRUCTIONS = Path(__file__).parents[1] / "instructions" / "diagnostician.md"
MINUTES = 60.0  # seconds in a minute
PROBE = "uv run --all-packages python -m whitechapel.train.diagnostics"
PROBE_COMMANDS = tuple(
    f"{PROBE}.{probe} --help  (then run it)" for probe in ("critic_probe", "agreement_probe", "reward_breakdown")
)


@dataclass(frozen=True)
class AgentDiagnostician:
    """Why a population is or isn't improving (doc/universal-trainer.md,
    "Diagnostician"). After a generation: the framework's run diagnostics
    (doc/diagnostics.md) written to the league's report/runs.txt, read by an
    agent into plain findings. After a warm-up round: the rounds' agreement, as
    the consultant gives it (no runs to diagnose)."""

    config: ResearchConfig
    game: Game
    agent: Agent

    def diagnose(self, unit: Unit) -> Diagnosis:
        consultant = LeagueConsultant(self.config, self.game)
        if unit.kind == UnitKind.warmupRound:
            return Diagnosis(tuple(consultant.warmUp().splitlines()), None)
        report = self._report()
        job = AgentJob(
            INSTRUCTIONS,
            {"the runs' diagnoses": report.read_text(), "the league's summary": consultant.summary()},
            PROBE_COMMANDS,
            Path.cwd(),
            timedelta(seconds=self.config.diagnoseMinutes * MINUTES),
        )
        findings = json.loads(self.agent.run(job))["findings"]
        return Diagnosis(tuple(str(f) for f in findings), report)

    def _report(self) -> Path:
        """Every finished run diagnosed (each once), the table written to report/runs.txt."""
        folder = leagueFolder(self.config)
        with Registry(paths.registryPath(folder)) as registry:
            text = runsReport(diagnose(self.game, registry, self.config.diagnosisWorkers))
        report = folder / "report" / "runs.txt"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(text + "\n")
        return report
