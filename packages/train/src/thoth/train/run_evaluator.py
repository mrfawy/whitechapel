import logging
import shutil
from typing import Any

from torch import nn

from thoth.agents.paths import portable
from thoth.telemetry.trace_files import writeTrace
from thoth.train.evaluation_games import EvaluationGames
from thoth.train.evaluation_log import EvaluationLog
from thoth.train.evaluation_matches import EvaluationMatches
from thoth.train.run_outputs import BEST, LAST, RunOutputs
from thoth.train.seat_games import SeatGames
from thoth.train.train_result import TrainResult
from thoth.train.win_record import WinRecord

log = logging.getLogger(__name__)

BASELINE = "random"  # the bot of the learner's side its rates are read against, on the same games


class RunEvaluator:
    """A training run's evaluations, the same for every objective:
    each plays the run's evaluation games (EvaluationMatches) with the network
    being evaluated, from the evaluation's checkpoint (evaluations/<decisions>.pt,
    which a probe replays), and records each eval opponent's games in the
    run's log (EvaluationLog: TensorBoard, the console, every checkpoint's
    record); with the run's telemetry on, the games are traced
    (traces/eval-<decisions>, the learner named by that checkpoint). The best
    evaluation's network is the run's best.pt. Before the first, the side's
    random bot plays the same games once: the baseline the rates are read
    against."""

    def __init__(self, outputs: RunOutputs, matches: EvaluationMatches, evaluations: EvaluationLog):
        self.outputs, self.matches, self.evaluations = outputs, matches, evaluations
        self.bestRate: float | None = None  # the best evaluation's rate so far
        self.lastGames: tuple[SeatGames, ...] = ()  # the latest evaluation's games, per opponent and seat

    @classmethod
    def open(cls, outputs: RunOutputs, episode: str) -> "RunEvaluator":
        """The evaluations of the run `outputs` writes, each game one `episode`,
        read against the random bot's rate on the same games."""
        request, config = outputs.request, outputs.request.config
        matches = EvaluationMatches(request.game, config, episode, request.playMatches)
        baseline = matches.played(BASELINE, traced=False).total.rate(config.metric, config.side)
        log.info(
            f"a random {config.side.value} has a {config.metric} rate of {baseline:.1%} against "
            + ", ".join(opponent.label for opponent in config.evaluated)
        )
        return cls(outputs, matches, outputs.evaluations(baseline))

    def evaluate(self, decisions: int, networks: tuple[nn.Module, nn.Module], /, **meta: Any) -> WinRecord:
        """The networks after `decisions` decisions evaluated: saved as the
        evaluation's checkpoint (its record, and `meta`), which the evaluation
        games play, recorded, saved again with the evaluation in its record,
        and copied to best.pt when no evaluation before did better. Returns its
        record over every eval game."""
        checkpoint = self.outputs.saveEvaluation(decisions, networks, self.evaluations, **meta)  # the matches play it
        played = self.played(portable(checkpoint), RunOutputs.traceName(decisions))
        record = self.evaluations.record(decisions, played.tallies, played.seats)
        self.lastGames = tuple(played.seated)
        self.outputs.saveEvaluation(
            decisions, networks, self.evaluations, **meta
        )  # its record holds this evaluation now
        if self.bestRate is None or record.rate > self.bestRate:
            self.bestRate = record.rate
            shutil.copyfile(checkpoint, self.outputs.folder / BEST)
        return record

    def played(self, player: str, trace: str) -> EvaluationGames:
        """`player` (a spec) on the run's evaluation games; with the run's
        telemetry on, their games written as its trace `trace`."""
        played = self.matches.played(player, traced=self.outputs.request.config.telemetry)
        games = played.trace(trace)
        if games is not None:
            writeTrace(games, self.outputs.trace(trace))
        return played

    def result(self, seconds: float, stopped: str) -> TrainResult:
        """The run's result, after `seconds`, ended for the reason `stopped`."""
        folder = self.outputs.folder
        return TrainResult(
            self.outputs.runId,
            folder / BEST,
            folder / LAST,
            self.bestRate or 0.0,
            self.evaluations.baseline,
            self.evaluations.lastRate,
            tuple(self.evaluations.evaluations),
            seconds,
            stopped,
            lastGames=self.lastGames,
        )
