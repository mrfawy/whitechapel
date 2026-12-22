import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from whitechapel.research import repository
from whitechapel.research.agent.agent import Agent
from whitechapel.research.agent.agent_job import AgentJob
from whitechapel.research.contracts import codec
from whitechapel.research.contracts.briefing import Briefing
from whitechapel.research.contracts.decision import Decision
from whitechapel.research.research_config import ResearchConfig

INSTRUCTIONS = Path(__file__).parents[1] / "instructions" / "crew.md"
MINUTES = 60.0  # seconds in a minute
CONSULTANT = "uv run --all-packages python -m whitechapel.research.consultant"
PROBE = "uv run --all-packages python -m whitechapel.train.diagnostics"
LEAGUE = "uv run --all-packages python -m whitechapel.train.league"
PROBES = ("match_probe", "critic_probe", "agreement_probe", "reward_breakdown")


@dataclass(frozen=True)
class AgentCrew:
    """The crew as one agent (doc/universal-trainer.md, "Crew"): it reads its
    briefing and its instructions (instructions/crew.md, which the human edits
    to steer it), may ask the consultant and change anything outside the
    harness in its working copy of the research branch, commits its change, and
    answers with its decision. The decision is checked against the contract:
    its change must be a commit of the branch."""

    config: ResearchConfig
    agent: Agent

    def decide(self, briefing: Briefing) -> Decision:
        crew = self.config.crewCheckout
        job = AgentJob(
            INSTRUCTIONS,
            {
                "your briefing (JSON)": json.dumps(codec.briefingPayload(briefing), indent=1),
                "the harness (never change these)": "\n".join(self.config.harness),
                "the league's fixed keys (never change them)": ", ".join(self.config.fixedKeys),
                "your branch": self.config.branch,
                "your probes folder (outside git: a custom probe goes here)": str(self.config.folder / "probes"),
            },
            (
                f"{CONSULTANT} standings | summary | runs | warmup | ledger | probes  (the league and the ledger)",
                f"{LEAGUE} --config {self.config.leagueConfig} --diagnose  (the run diagnostics: every finished run, "
                f"each once, to the league's report/runs.txt, which `{CONSULTANT} runs` shows)",
                *(f"{PROBE}.{probe} --help  (then run it)" for probe in PROBES),
                "git (commit your change on your branch; one commit per decision)",
                "make lint, make test-fast (the gate runs them too)",
                "anything else in your working copy",
            ),
            crew,
            timedelta(seconds=self.config.decideMinutes * MINUTES),
        )
        decision = codec.decisionOf(json.loads(self.agent.run(job)))
        if decision.change is not None and not repository.exists(crew, decision.change.commit):
            raise ValueError(f"the change's commit {decision.change.commit} isn't on the branch")
        return decision
