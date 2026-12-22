"""Every finished training run of a league, diagnosed (doc/diagnostics.md):
what its own record says early against late, and how its end network plays next
to its start network. `make league-diagnostics` writes the table to
report/runs.txt; each run's diagnosis is kept beside its checkpoints, so a run
is diagnosed once, and a league can be diagnosed while it runs."""

import functools
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.core.population import population
from whitechapel.train import paths
from whitechapel.train.diagnostics.probe_job import ProbeJob
from whitechapel.train.diagnostics.run_diagnosis import RunDiagnosis
from whitechapel.train.diagnostics.run_probe import probe
from whitechapel.train.diagnostics.training_curves import TrainingCurves
from whitechapel.train.league.models import BestResponse
from whitechapel.train.league.registry import Registry
from whitechapel.train.workers import inWorkers, oneThread

PROBE_GAMES = 20  # games a run's end network plays for its diagnosis
PROBE_SEEDS = 70_000_000  # the probes' games, apart from every other game's seeds
DIAGNOSIS = "diagnosis.json"


def diagnose(game: Game, registry: Registry, workers: int, games: int = PROBE_GAMES) -> list[RunDiagnosis]:
    """Every finished run's diagnosis, in the order the runs started: kept ones
    read back, the others made now, `workers` runs at a time."""
    finished = [r for r in registry.generations.responses() if r.path is not None and r.run is not None]
    missing = [r for r in finished if not _kept(r).exists()]
    jobs = {_job(game, registry, r, games): r for r in missing}
    for job, result in inWorkers(functools.partial(probe, game), list(jobs), workers, oneThread):
        response = jobs[job]
        run = response.run or ""
        RunDiagnosis(
            run,
            response.population,
            response.role.value,
            response.generationId,
            TrainingCurves.read(paths.TB_LOGS / run),
            result,
        ).save(_kept(response))
    return [RunDiagnosis.load(_kept(r)) for r in finished]


def runsReport(diagnoses: list[RunDiagnosis]) -> str:
    """The diagnoses as a table, by generation."""
    lines = [LEGEND]
    for generation in sorted({d.generation for d in diagnoses}):
        lines.append(f"generation {generation}")
        lines += [_line(d) for d in diagnoses if d.generation == generation]
    return "\n".join(lines)


LEGEND = """each training run: its own evaluations (start -> end), how far it moved its policy (the share of its
positions where its likeliest move changed, and the divergence from its start network), its entropy, critic
loss and training returns (first quarter of its updates -> last), and its end network's own games against
its generation's opponents: won, the outcome and shaping parts of its returns, how much of the returns its
critic explains, and its decisions of each kind per game (how to read it: doc/diagnostics.md)
"""


def _line(d: RunDiagnosis) -> str:
    c, p = d.curves, d.probe
    kinds = ", ".join(f"{kind} {count:.1f}" for kind, count in p.kinds.items())
    explained = f"{p.criticExplained:.0%}" if p.criticExplained is not None else "-"
    return (
        f"  {d.population:13s} {d.role:17s} evaluations {_pair(c.evaluations, '.0%')} | moved {p.changed:.0%} "
        f"(KL {p.klFromStart:.2f}) | entropy {_pair(c.entropy, '.2f')} | critic loss {_pair(c.criticLoss, '.3f')} "
        f"| returns {_pair(c.returns, '.2f')} | its games: won {p.winRate:.0%}, outcome {p.outcome:+.2f}, "
        f"shaping {p.shaping:+.2f}, critic explains {explained}; per game {kinds}"
    )


def _pair(pair: tuple[float, float] | None, form: str) -> str:
    return f"{pair[0]:{form}} -> {pair[1]:{form}}" if pair is not None else "-"


def _kept(response: BestResponse) -> Path:
    return Path(response.path or "").parent / DIAGNOSIS


def _job(game: Game, registry: Registry, response: BestResponse, games: int) -> ProbeJob:
    """A run's probe: its start and end networks, against its opponents'
    players of its generation's start mix (all of them, evenly, without one)."""
    players = population(game, response.population)
    opponents = players.opponents(game)
    mix = registry.generations.startMix(response.generationId)
    others = [registry.players.player(i) for i in mix]
    weighted = [(p.spec, mix[p.id]) for p in others if p.population == opponents.name and mix[p.id] > 0]
    if not weighted:
        weighted = [(p.spec, 1.0) for p in registry.players.all(opponents)]
    return ProbeJob(
        players,
        response.init,
        response.path or "",
        tuple(spec for spec, _ in weighted),
        tuple(weight for _, weight in weighted),
        games,
        PROBE_SEEDS + 1_000 * response.id,
    )
