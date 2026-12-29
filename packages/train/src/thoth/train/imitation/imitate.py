"""The imitate objective: a
network copies a teacher, whatever policy the run's `[<side>.imitate]` table
names (a scripted bot or a checkpoint), from the teacher's games against the
run's training opponents: a warm-up, whose network can be a league's base,
which reinforcement learning then improves on. AlphaStar starts its agents the same
way, from a network trained on human games.

Round 1 records the teacher's own games (behavioural cloning). Each later
round (DAgger) records the network's own games, labelled with what the teacher
would have done, and trains on everything recorded so far; the rounds go on
until they stop gaining, as a PPO run's evaluations stop it. The actor learns
the teacher's labels (cross-entropy over the legal moves), the critic the
returns of the games played (the network's own, once it has played), so that
the first PPO updates judge moves by a sensible value. Before round 1 and after each round the
network is evaluated against the run's eval opponents as a PPO run's is
(imitation_run.py, train/run_evaluator.py): its network checkpointed
(evaluations/<decisions>.pt) and, with telemetry on, its games traced
(traces/eval-<decisions>); the teacher plays the same games
once.
"""

import logging
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from thoth.core.game import Game
from thoth.train.imitation.demonstrations import Demonstrations
from thoth.train.imitation.holdout_score import HoldoutScore
from thoth.train.imitation.imitation_result import ImitationResult
from thoth.train.imitation.imitation_run import ImitationRun
from thoth.train.imitation.imitation_task import ImitationTask
from thoth.train.imitation.recording_plan import RecordingPlan
from thoth.train.imitation.round_evaluation import RoundEvaluation
from thoth.train.imitation.student import Student
from thoth.train.imports import playerName
from thoth.train.patience import Patience
from thoth.train.run_episode import checkedEpisode
from thoth.train.run_evaluator import RunEvaluator
from thoth.train.run_name import runName
from thoth.train.run_outputs import RunOutputs
from thoth.train.stop_flag import StopFlag
from thoth.train.train_request import TrainRequest
from thoth.train.train_result import TrainResult

log = logging.getLogger(__name__)

HOLDOUT = 0.1  # share of each round's decisions kept out of training, to measure the agreement
ROUND_SEEDS = 1_000_000  # each DAgger round's games on seeds of their own, apart from the last round's
EPOCH_PATIENCE = 2  # a round's epochs stop after this many in a row without a gain beyond noise

RoundDone = Callable[[Student, dict[str, Any]], RoundEvaluation]  # a round's network evaluated and saved


def run(request: TrainRequest) -> TrainResult:
    """Copy the run's teacher into its side's network over the rounds, each
    evaluated against the run's eval opponents; returns its checkpoints (the
    best round's, and the last), its rates next to its teacher's, its agreement
    and why its rounds ended (a raised stop flag in its folder ends them after
    the round under way: train/stop_flag.py)."""
    started = time.time()
    game, config = request.game, request.config
    episode = checkedEpisode(game, config, game.episodes[-1])
    if episode != game.episodes[-1]:
        raise ValueError(f"an imitate run copies whole games ({game.episodes[-1]}), not {episode!r}")
    task = ImitationTask.of(game, config)
    with ExitStack() as resources:
        outputs = RunOutputs.open(resources, request, task.network, runName(config, task.network, episode))
        evaluator = RunEvaluator.open(outputs, episode)
        imitation = ImitationRun(evaluator)
        teacherRate = imitation.teacherRate(task.stage.teacher)
        copied = learn(game, task, record(game, task), imitation.roundDone, StopFlag(outputs.folder))
        outputs.recordStop(copied.stopped)
    result = evaluator.result(time.time() - started, copied.stopped)
    return replace(result, teacherRate=teacherRate, agreement=copied.agreement)


def record(game: Game, task: ImitationTask) -> Demonstrations:
    """Round 1: the teacher's decisions in its own games against the stage's opponents."""
    stage = task.stage
    log.info(
        f"{stage.name}: recording {stage.decisions:,} decisions of {playerName(stage.teacher)} "
        f"against {', '.join(map(playerName, stage.opponents))}"
    )
    return Demonstrations.record(game, _plan(task, stage.teacher, task.seed), stage.decisions, task.workers)


def learn(
    game: Game, task: ImitationTask, first: Demonstrations, roundDone: RoundDone, stop: StopFlag | None = None
) -> ImitationResult:
    """The stage's rounds from `first`, the teacher's recording: round 1
    trains on it, each later round adds the network's own games, labelled by
    the teacher, and trains on all of it. `roundDone` evaluates and saves the
    start network, then each round's, and says where it is, for the next round
    to play; a raised `stop` flag ends the rounds before the next one.

    The rounds stop as a PPO run's evaluations stop it (train/patience.py):
    once the stage's `patience` rounds in a row gain nothing beyond noise in
    their evaluations over the last that did (at first, the start network's),
    there are no more rounds. A round's epochs are capped and stop sooner
    (early stopping): after EPOCH_PATIENCE epochs in a row that improve on its
    best neither the agreement nor the critic's error on the held-out
    decisions beyond noise."""
    stage = task.stage
    torch.manual_seed(task.seed)
    student = Student(game, task)
    patience = Patience(stage.patience)
    patience.observe(0, roundDone(student, _meta(stage.name, 0, [])).record)  # the start network
    training, holdout = first.split(HOLDOUT, task.seed)
    del first  # its two parts hold it all: one copy in memory, not two
    epochs = [_trainRound(student, training, holdout, 1)]
    evaluated = _evaluated(roundDone, student, patience, _meta(stage.name, len(training) + len(holdout), epochs))
    while not patience.exhausted:
        if stop is not None and stop.raised:
            stopped = StopFlag.reason(len(training) + len(holdout))
            return ImitationResult(student.score(holdout).agreement.value, stopped)
        number = len(epochs) + 1
        training, holdout = _withOwnGames(game, task, (training, holdout), evaluated.network, number)
        epochs.append(_trainRound(student, training, holdout, number))
        evaluated = _evaluated(roundDone, student, patience, _meta(stage.name, len(training) + len(holdout), epochs))
    log.info(f"{stage.name}: {patience.noProgress}: no more rounds")
    return ImitationResult(student.score(holdout).agreement.value, patience.noProgress)


def _evaluated(roundDone: RoundDone, student: Student, patience: Patience, meta: dict[str, Any]) -> RoundEvaluation:
    """The round's network evaluated and saved, its evaluation observed by the rounds' patience."""
    evaluated = roundDone(student, meta)
    patience.observe(meta["decisions"], evaluated.record)
    return evaluated


def _withOwnGames(
    game: Game, task: ImitationTask, recorded: tuple[Demonstrations, Demonstrations], playing: Path, number: int
) -> tuple[Demonstrations, Demonstrations]:
    """Round `number`'s training and held-out decisions: everything recorded so
    far (the last round's held-out moves train now) and the network's own new
    games, played by `playing` and labelled by the teacher, of which a share is held out."""
    log.info(f"{task.stage.name} round {number}: recording the network's own games")
    plan = _plan(task, str(playing), task.seed + ROUND_SEEDS * (number - 1))
    own = Demonstrations.record(game, plan, task.stage.decisions, task.workers)
    ownTraining, ownHoldout = own.split(HOLDOUT, task.seed + number)
    training, holdout = recorded
    return training + holdout + ownTraining, ownHoldout


def _trainRound(student: Student, training: Demonstrations, holdout: Demonstrations, number: int) -> int:
    """Up to the stage's epochs over `training`, stopping after EPOCH_PATIENCE
    in a row that improve on the best neither beyond noise (HoldoutScore);
    returns the epochs trained."""
    stage = student.task.stage
    best: HoldoutScore | None = None
    stale = 0  # epochs in a row without a gain
    for epoch in range(1, stage.maxEpochs + 1):
        losses = student.trainEpoch(training)
        score = student.score(holdout)
        log.info(
            f"{stage.name} round {number} epoch {epoch}/{stage.maxEpochs}: {losses.line()}, "
            f"agrees with {playerName(stage.teacher)} on {score.agreement.value:.1%} "
            f"of the held-out moves (critic's error there {score.valueLoss:.3f})"
        )
        stale = stale + 1 if best is not None and not score.improvesOn(best) else 0
        if stale == EPOCH_PATIENCE:
            log.info(f"{stage.name} round {number}: {stale} epochs without a gain beyond noise, its epochs stop")
            return epoch
        best = score if best is None else best.bestOf(score)
    return stage.maxEpochs


def _plan(task: ImitationTask, player: str, seed: int) -> RecordingPlan:
    """The stage's recording with `player` playing the side, labelled by its teacher."""
    stage = task.stage
    return RecordingPlan(
        task.side, stage.teacher, player, stage.opponents, stage.keep, seed, task.rewards, task.network.representations
    )


def _meta(stage: str, decisions: int, epochs: list[int]) -> dict[str, Any]:
    """A round's checkpoint record: the decisions it learned from, and the rounds and epochs it trained."""
    return {"stage": stage, "decisions": decisions, "rounds": len(epochs), "epochs": list(epochs)}
