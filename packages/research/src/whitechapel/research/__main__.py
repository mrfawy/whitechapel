"""The research loop (doc/universal-trainer.md): a study trains its league unit
by unit, each evaluated, diagnosed and decided on by the crew, with the human
mostly off the loop. Run on the training machine, from the repository's root:

    make research-setup            # once: the research branch and its two working copies
    make research                  # the loop, forever (it resumes where it stopped)
    make research-status           # the last unit's messages, the questions waiting, the ledger
    make research-answer QUESTION=3 TEXT="..."

Its settings are packages/research/config/research.toml."""

import argparse
import time
from pathlib import Path

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.research import repository
from whitechapel.research.agent.claude_code_agent import ClaudeCodeAgent
from whitechapel.research.applier.league_applier import LeagueApplier
from whitechapel.research.components import Components
from whitechapel.research.contracts.ledger_line import LedgerLine
from whitechapel.research.crew.agent_crew import AgentCrew
from whitechapel.research.diagnostician.agent_diagnostician import AgentDiagnostician
from whitechapel.research.evaluator.league_evaluator import LeagueEvaluator
from whitechapel.research.gate.repository_gate import RepositoryGate
from whitechapel.research.orchestrator import Orchestrator
from whitechapel.research.reporter.note_reporter import NoteReporter
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.store.study_store import StudyStore
from whitechapel.research.study_game import gameOf
from whitechapel.research.trainer.local_trainer import LocalTrainer
from whitechapel.train import paths
from whitechapel.train.console import logToConsole, logToFile

STATUS_MESSAGES = 12  # the last messages the status shows


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setup", action="store_true", help="make the research branch and its working copies, and exit")
    p.add_argument("--status", action="store_true", help="print the study's state and exit")
    p.add_argument("--answer", nargs=2, metavar=("QUESTION", "TEXT"), help="answer a question waiting, and exit")
    p.add_argument("--steps", type=int, default=0, help="steps to take (0: forever)")
    addOptions(p, ResearchConfig)
    args = parseWithConfig(p, argv)
    config = ResearchConfig(**optionsOf(ResearchConfig, args))
    if args.setup:
        setUp(config)
        return
    with StudyStore(config.storePath) as store:
        if args.status or args.answer:
            print(answered(store, args.answer) if args.answer else status(store))
            return
        with logToFile(config.folder / "research.log"):
            Orchestrator(config, store, components(config, store)).run(args.steps)


def components(config: ResearchConfig, store: StudyStore) -> Components:
    """The study's components as they are filled for now: the league on this
    machine, Claude Code for the agents, fixed code for the rest."""
    game, agent = gameOf(config), ClaudeCodeAgent(config.agentCommand)
    trainer = LocalTrainer(config)
    return Components(
        trainer=trainer,
        evaluator=LeagueEvaluator(config, game),
        diagnostician=AgentDiagnostician(config, game, agent),
        crew=AgentCrew(config, agent),
        gate=RepositoryGate(config),
        applier=LeagueApplier(config, trainer),
        reporter=NoteReporter(config, store),
        head=lambda: repository.git(config.crewCheckout, "rev-parse", config.branch),
        wait=time.sleep,
    )


def setUp(config: ResearchConfig) -> None:
    """The research branch (from this working copy's commit) and its two working
    copies, each seeing this one's training/ (the leagues, their checkpoints)."""
    root = Path.cwd()
    if not repository.exists(root, config.branch):
        repository.git(root, "branch", config.branch)
    for checkout, detached in ((config.crewCheckout, False), (config.trainerCheckout, True)):
        if not checkout.exists():
            mode = ["--detach", str(checkout), config.branch] if detached else [str(checkout), config.branch]
            repository.git(root, "worktree", "add", "--quiet", *mode)
        link = checkout / paths.TRAINING.name
        if not link.exists():
            link.symlink_to((root / paths.TRAINING.name).resolve(), target_is_directory=True)
    print(f"study {config.study}: branch {config.branch}, the crew in {config.crewCheckout}, "
          f"the trainer in {config.trainerCheckout}")  # fmt: skip


def status(store: StudyStore) -> str:
    unit = store.latestUnit()
    if unit is None:
        return "the study hasn't started"
    lines = [f"{unit.label}:"] + [f"  {m.at:%Y-%m-%d %H:%M} UTC  {m.kind.value} from {m.origin}"
                                  for m in store.messagesOf(unit)[-STATUS_MESSAGES:]]  # fmt: skip
    waiting = store.questions(openOnly=True)
    lines += ["questions waiting:"] + [f"  [{q.id}] {q.text} (default: {q.default})" for q in waiting]
    lines += ["ledger:"] + [_ledgerLine(line) for line in store.ledger()]
    return "\n".join(lines)


def _ledgerLine(line: LedgerLine) -> str:
    """A change, and why the crew kept or discarded it once it has."""
    why = f" (because {line.judgement})" if line.judgement else ""
    return f"  {line.commit[:8]} {line.status}: {line.hypothesis}{why}"


def answered(store: StudyStore, answer: list[str]) -> str:
    questionId, text = int(answer[0]), answer[1]
    store.answer(questionId, text)
    return f"answered question {questionId}: the crew reads it at its next decision"


if __name__ == "__main__":
    main()
