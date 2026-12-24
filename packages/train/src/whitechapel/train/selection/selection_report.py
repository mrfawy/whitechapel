"""A selection's report: what every candidate's trial is (and its preparation,
for a kind that has one), then per candidate its preparation, its evaluations
(the total and each eval opponent's), why it stopped, its final rate and its
gain over the baseline's with that gain's noise and the verdict (better, level
or worse beyond noise), and last the choice: the best of the candidates better
than the baseline, or none."""

from whitechapel.train.evaluation import Evaluation
from whitechapel.train.objective import Objective
from whitechapel.train.selection.candidate_result import CandidateResult
from whitechapel.train.selection.preparation_result import PreparationResult
from whitechapel.train.selection.selection_plan import SelectionPlan
from whitechapel.train.selection.verdict import Verdict
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.weighted_opponent import WeightedOpponent
from whitechapel.train.win_record import WinRecord

TOTAL = "total"  # the column of every eval opponent's games together
DECISIONS = "decisions"
CELL_WIDTH = len("100% ± 10%")
POINTS = 100  # a rate's difference in points


def selectionReport(plan: SelectionPlan, results: dict[str, CandidateResult]) -> str:
    """The report so far: the candidates not run yet say so."""
    baseline = results.get(plan.baseline)
    lines = headerLines(plan)
    for label in plan.labels:
        lines += ["", *candidateLines(plan, label, results.get(label), baseline)]
    lines += ["", choiceLine(plan, results), "", *LEGEND]
    return "\n".join(lines)


def headerLines(plan: SelectionPlan) -> list[str]:
    """What every candidate's trial is, and its preparation."""
    run, schedule = plan.shared, plan.shared.schedule
    side = run.side.value
    start = f"its {plan.preparationName}" if plan.preparation is not None else run.start or "a new network"
    lines = [
        f"{plan.kind} selection {plan.name}: which {plan.varied} teaches {side} best, against the baseline "
        f"{plan.baseline}",
        f"each candidate: a ppo run of {side} from {start}, up to {schedule.budget:,} decisions against "
        f"{opponentsText(run.trainingOpponents)} (an evaluation every {schedule.evalEvery:,}, patience "
        f"{schedule.patience}), the same run but for its {plan.varied}",
        f"each evaluation: {run.evalGames} games against {opponentsText(run.evaluated)}; its {run.metric} rate",
    ]
    if plan.preparation is not None:
        lines.insert(1, preparationText(plan.preparationName, plan.preparation))
    return lines


def preparationText(name: str, preparation: TrainConfig) -> str:
    """What every candidate's preparation is."""
    copying = (
        f" copying {preparation.imitate.teacher} in its games" if preparation.objective == Objective.imitate else ""
    )
    return (
        f"first, each candidate's {name}: its {preparation.objective.value} run{copying} against "
        f"{opponentsText(preparation.trainingOpponents)}, the same but for its network; its trial starts from it"
    )


def opponentsText(opponents: tuple[WeightedOpponent, ...]) -> str:
    return ", ".join(f"{opponent.label} (weight {opponent.weight:g})" for opponent in opponents)


def candidateLines(
    plan: SelectionPlan, label: str, result: CandidateResult | None, baseline: CandidateResult | None
) -> list[str]:
    """A candidate's preparation, trial, evaluations, final rate and verdict."""
    name = f"{label} (the baseline)" if label == plan.baseline else label
    if result is None:
        return [f"{name}: not run yet"]
    prepared = [] if result.preparation is None else [preparedLine(plan.preparationName, result.preparation)]
    return [
        f"{name}: run {result.run}, {result.minutes:.0f} minutes; stopped: {result.stopped}",
        *prepared,
        *evaluationTable(result.evaluations),
        f"  final {cell(result.final)}" + gainText(plan, result, baseline),
    ]


def preparedLine(name: str, preparation: PreparationResult) -> str:
    """A candidate's preparation: its run, cost and rate (an imitation's beside its teacher's)."""
    teacher = "" if preparation.teacherRate is None else f", its teacher's {preparation.teacherRate:.0%}"
    agreement = "" if preparation.agreement is None else f", agreeing on {preparation.agreement:.0%} of its moves"
    return (
        f"  {name}: run {preparation.run}, {preparation.minutes:.0f} minutes, its rate {preparation.rate:.0%}"
        f"{teacher}{agreement}; stopped: {preparation.stopped}"
    )


def gainText(plan: SelectionPlan, result: CandidateResult, baseline: CandidateResult | None) -> str:
    """The candidate's gain over the baseline's final rate, its noise and its verdict."""
    if result.label == plan.baseline:
        return ""
    if baseline is None:
        return "; its gain over the baseline once the baseline has run"
    gain = result.final.estimate().minus(baseline.final.estimate())
    return (
        f"; over the baseline {gain.value * POINTS:+.0f} ± {gain.margin * POINTS:.0f} points: "
        f"{verdictOf(result, baseline).value}"
    )


def verdictOf(result: CandidateResult, baseline: CandidateResult) -> Verdict:
    return Verdict.of(result.final.estimate(), baseline.final.estimate())


def evaluationTable(evaluations: tuple[Evaluation, ...]) -> list[str]:
    """One row per evaluation: its decisions, its total and each eval opponent's rate."""
    labels = [TOTAL, *evaluations[0].opponents]
    width = max(CELL_WIDTH, *(len(label) for label in labels)) + 2
    header = f"  {DECISIONS:>{len(DECISIONS) + 2}}" + "".join(f"{label:>{width}}" for label in labels)
    return [header, *(rowOf(evaluation, width) for evaluation in evaluations)]


def rowOf(evaluation: Evaluation, width: int) -> str:
    records = [evaluation.total, *evaluation.opponents.values()]
    return f"  {evaluation.decisions:>{len(DECISIONS) + 2},}" + "".join(f"{cell(r):>{width}}" for r in records)


def cell(record: WinRecord) -> str:
    """A rate and its noise: two standard errors."""
    return f"{record.rate:.0%} ± {record.estimate().margin:.0%}"


def choiceLine(plan: SelectionPlan, results: dict[str, CandidateResult]) -> str:
    """The candidate with the highest final rate among those better than the baseline, or none."""
    waiting = [label for label in plan.labels if label not in results]
    if waiting:
        return f"selection: waiting for {', '.join(waiting)}"
    baseline = results[plan.baseline]
    candidates = [results[label] for label in plan.labels if label != plan.baseline]
    better = [result for result in candidates if verdictOf(result, baseline) == Verdict.better]
    if not better:
        return f"selection: none beats the baseline ({plan.baseline})"
    best = max(better, key=lambda result: result.final.rate)
    return (
        f"selection: {best.label}, the highest final rate ({best.final.rate:.0%}) of those better than "
        f"the baseline ({', '.join(result.label for result in better)})"
    )


LEGEND = [
    "a rate ± its noise: two standard errors; final: the last evaluation, the network the run ends with (last.pt)",
    "over the baseline: the final rates' difference ± two standard errors of it; better or worse beyond it, "
    "level within it",
]
