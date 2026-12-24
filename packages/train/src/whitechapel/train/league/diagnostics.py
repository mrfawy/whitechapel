"""Every finished training run of a league, diagnosed (doc/diagnostics.md):
what its own record says early against late (TrainingCurves), and what the
probes `moved`, `critic`, `rewards` and `kinds` answer on its last
evaluation's trace (doc/telemetry.md, "Probes"). `make league-diagnostics`
writes the table to report/runs.txt; each probe's result is kept beside the
trace (traces/probes/<probe>/eval-<decisions>.json in the run's folder), so a
run is probed once, and a league can be diagnosed while it runs."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from whitechapel.agents.paths import checkpointPath
from whitechapel.probes.trace_answers import TraceAnswers
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.train import paths
from whitechapel.train.diagnostics.run_diagnosis import RunDiagnosis
from whitechapel.train.diagnostics.training_curves import TrainingCurves
from whitechapel.train.evaluation import Evaluation
from whitechapel.train.league.models import BestResponse
from whitechapel.train.league.registry import Registry
from whitechapel.train.run_outputs import RunOutputs, runEvaluations
from whitechapel.train.workers import inWorkers, oneThread

NO_EVALUATION = "its run recorded no evaluation"


def diagnose(registry: Registry, workers: int) -> list[RunDiagnosis]:
    """Every finished run's diagnosis, in the order the runs started: the
    probes' kept results read back, the others measured now, `workers` runs
    at a time."""
    finished = [r for r in registry.generations.responses() if r.path is not None and r.run is not None]
    records = [_record(response) for response in finished]
    bases = [trace for _, _, trace in records if trace is not None]
    answered = dict(inWorkers(probedTrace, bases, workers, oneThread))
    return [_diagnosis(response, evaluations, trace, answered) for response, evaluations, trace in records]


def _record(response: BestResponse) -> tuple[BestResponse, list[Evaluation], Path | None]:
    """A finished run, its evaluations (its checkpoint's record of them) and where its last one's trace is."""
    checkpoint = checkpointPath(response.path or "")
    evaluations = runEvaluations(checkpoint)
    return response, evaluations, lastTrace(checkpoint, evaluations)


def probedTrace(base: Path) -> TraceAnswers:
    """The diagnosis' probes on the trace at `base` (a worker's job): their kept results, or measured now."""
    return TraceAnswers.kept([PROBES.probe(name).withSettings([]) for name in DIAGNOSIS_PROBES], base)


def lastTrace(checkpoint: Path, evaluations: Sequence[Evaluation]) -> Path | None:
    """Where the last evaluation's trace of the run that saved `checkpoint` is
    (it may not be there: a run with its telemetry off traced nothing); None
    for a run that recorded no evaluation."""
    return RunOutputs.traceIn(checkpoint.parent, evaluations[-1].decisions) if evaluations else None


def runsReport(diagnoses: list[RunDiagnosis]) -> str:
    """The diagnoses as a table, by generation."""
    lines = [LEGEND]
    for generation in sorted({d.generation for d in diagnoses}):
        lines.append(f"generation {generation}")
        for diagnosis in (d for d in diagnoses if d.generation == generation):
            lines += [_line(diagnosis), *_refusals(diagnosis)]
    return "\n".join(lines)


LEGEND = """each training run: its own evaluations (its first -> its last, by its metric), its entropy, critic loss
and training returns (first quarter of its updates -> last, from TensorBoard), and the probes on its last
evaluation's games (its trace): how far its network moved from its start (the share of its positions where its
likeliest move changed, and the KL from its start network), its entropy there, how much of its returns its critic
explains, the outcome and shaping parts of its rewards per game, and its decisions of each kind per game (how to
read it: doc/diagnostics.md)
"""


def _diagnosis(
    response: BestResponse, evaluations: Sequence[Evaluation], trace: Path | None, answered: dict[Path, TraceAnswers]
) -> RunDiagnosis:
    run = response.run or ""
    curves = TrainingCurves.read(paths.TB_LOGS / run, evaluations)
    answers = answered[trace] if trace is not None else TraceAnswers({}, dict.fromkeys(DIAGNOSIS_PROBES, NO_EVALUATION))
    return RunDiagnosis(run, response.side, response.role.value, response.generationId, curves, trace, answers)


def _line(d: RunDiagnosis) -> str:
    c = d.curves
    curves = (
        f"evaluations {_pair(c.evaluations, '.0%')} | entropy {_pair(c.entropy, '.2f')} "
        f"| critic loss {_pair(c.criticLoss, '.3f')} | returns {_pair(c.returns, '.2f')}"
    )
    numbers = {name: result.numbers() for name, result in d.answers.results.items()}
    probes = "; ".join(_probeAnswer(name, numbers.get(name), d.side) for name in DIAGNOSIS_PROBES)
    return f"  {d.side:7s} {d.role:17s} {curves} | its last evaluation's games: {probes}"


def _probeAnswer(name: str, numbers: dict[str, float] | None, side: str) -> str:
    """A probe's headline numbers in a few words ("-": it refused)."""
    if numbers is None:
        return f"{name} -"
    return ANSWERS[name](numbers, side)


def _moved(numbers: dict[str, float], side: str) -> str:
    return f"moved {numbers['changed']:.0%} (KL {numbers['klFromStart']:.2f}), entropy {numbers['entropy']:.2f}"


def _critic(numbers: dict[str, float], side: str) -> str:
    explained = numbers.get("explained")
    return f"critic explains {explained:.0%}" if explained is not None else "critic explains -"


def _rewards(numbers: dict[str, float], side: str) -> str:
    return f"outcome {numbers[f'{side}:outcome']:+.2f}, shaping {numbers[f'{side}:shaping']:+.2f}"


def _kinds(numbers: dict[str, float], side: str) -> str:
    own = {name.removeprefix(f"{side}:"): value for name, value in numbers.items() if name.startswith(f"{side}:")}
    return "per game " + (", ".join(f"{kind} {count:.1f}" for kind, count in own.items()) or "-")


# the probes run on each run's last evaluation trace, at their defaults, each with its words in the table
ANSWERS = {"moved": _moved, "critic": _critic, "rewards": _rewards, "kinds": _kinds}
DIAGNOSIS_PROBES = tuple(ANSWERS)


def _refusals(d: RunDiagnosis) -> list[str]:
    """Why probes didn't answer, each reason once with the probes it stopped."""
    byReason: defaultdict[str, list[str]] = defaultdict(list)
    for name, why in d.answers.refusals.items():
        byReason[why].append(name)
    return [f"    not probed ({', '.join(names)}): {why}" for why, names in byReason.items()]


def _pair(pair: tuple[float, float] | None, form: str) -> str:
    return f"{pair[0]:{form}} -> {pair[1]:{form}}" if pair is not None else "-"
