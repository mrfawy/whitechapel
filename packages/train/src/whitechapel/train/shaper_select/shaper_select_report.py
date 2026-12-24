"""A shaper selection's report: what every candidate's run is, then per
candidate its evaluations (the total and each eval opponent's), why it
stopped, its final rate and its gain over the baseline's with that gain's noise
and the verdict (better, level or worse beyond noise), and last the selection:
the best of the candidates better than the baseline, or none."""

from whitechapel.train.evaluation import Evaluation
from whitechapel.train.shaper_select.candidate_result import CandidateResult
from whitechapel.train.shaper_select.shaper_select_config import ShaperSelectConfig
from whitechapel.train.shaper_select.verdict import Verdict
from whitechapel.train.win_record import WinRecord

TOTAL = "total"  # the column of every eval opponent's games together
DECISIONS = "decisions"
CELL_WIDTH = len("100% ± 10%")
POINTS = 100  # a rate's difference in points


def shaperSelectReport(config: ShaperSelectConfig, results: dict[str, CandidateResult]) -> str:
    """The report so far: the candidates not run yet say so."""
    baseline = results.get(config.baseline)
    lines = headerLines(config)
    for shaper in config.shapers:
        lines += ["", *candidateLines(config, shaper, results.get(shaper), baseline)]
    lines += ["", selectionLine(config, results), "", *LEGEND]
    return "\n".join(lines)


def headerLines(config: ShaperSelectConfig) -> list[str]:
    """What every candidate's run is."""
    run, schedule = config.run, config.run.schedule
    side = run.side.value
    return [
        f"shaper selection {config.name}: which {side} shaper teaches best, against the baseline {config.baseline}",
        f"each candidate: a ppo run of {side} from {run.start or 'a new network'}, up to {schedule.budget:,} "
        f"decisions against {opponentsText(run.trainingOpponents)} (an evaluation every {schedule.evalEvery:,}, "
        f"patience {schedule.patience}), the same run but for its shaper",
        f"each evaluation: {run.evalGames} games against {opponentsText(run.evaluated)}; its {run.metric} rate",
    ]


def opponentsText(opponents) -> str:
    return ", ".join(f"{opponent.label} (weight {opponent.weight:g})" for opponent in opponents)


def candidateLines(
    config: ShaperSelectConfig, shaper: str, result: CandidateResult | None, baseline: CandidateResult | None
) -> list[str]:
    """A candidate's run, evaluations, final rate and verdict."""
    name = f"{shaper} (the baseline)" if shaper == config.baseline else shaper
    if result is None:
        return [f"{name}: not run yet"]
    return [
        f"{name}: run {result.run}, {result.minutes:.0f} minutes; stopped: {result.stopped}",
        *evaluationTable(result.evaluations),
        f"  final {cell(result.final)}" + gainText(config, result, baseline),
    ]


def gainText(config: ShaperSelectConfig, result: CandidateResult, baseline: CandidateResult | None) -> str:
    """The candidate's gain over the baseline's final rate, its noise and its verdict."""
    if result.shaper == config.baseline:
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


def selectionLine(config: ShaperSelectConfig, results: dict[str, CandidateResult]) -> str:
    """The candidate with the highest final rate among those better than the baseline, or none."""
    waiting = [shaper for shaper in config.shapers if shaper not in results]
    if waiting:
        return f"selection: waiting for {', '.join(waiting)}"
    baseline = results[config.baseline]
    candidates = [results[shaper] for shaper in config.shapers if shaper != config.baseline]
    better = [result for result in candidates if verdictOf(result, baseline) == Verdict.better]
    if not better:
        return f"selection: none beats the baseline ({config.baseline})"
    best = max(better, key=lambda result: result.final.rate)
    return (
        f"selection: {best.shaper}, the highest final rate ({best.final.rate:.0%}) of those better than "
        f"the baseline ({', '.join(result.shaper for result in better)})"
    )


LEGEND = [
    "a rate ± its noise: two standard errors; final: the last evaluation, the network the run ends with (last.pt)",
    "over the baseline: the final rates' difference ± two standard errors of it; better or worse beyond it, "
    "level within it",
]
