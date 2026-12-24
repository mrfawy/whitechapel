"""The imitate objective (doc/imitation-learning.md, doc/selectors.md): a
network copies a teacher, whatever policy the run's `[<side>.imitate]` table
names (a scripted bot or a checkpoint), from the teacher's games against the
run's training opponents; the warm-up's way to a league's base network, which
reinforcement learning then improves on. AlphaStar starts its agents the same
way, from a network trained on human games.

Round 1 records the teacher's own games (behavioural cloning). Each later
round (DAgger) records the network's own games, labelled with what the teacher
would have done, and trains on everything recorded so far. The actor learns
the teacher's labels (cross-entropy over the legal moves), the critic the
returns of the games played (the network's own, once it has played), so that
the first PPO updates judge moves by a sensible value. After each round the
network is evaluated against the run's eval opponents (imitation_run.py), and
the teacher once on the same games; as a PPO run's, each evaluation's network
is checkpointed (evaluations/<decisions>.pt) and, with telemetry on, its
games traced (traces/eval-<decisions>, doc/telemetry.md).
"""

import logging
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch

from whitechapel.core.game import Game
from whitechapel.train.envs import randomRate
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.holdout_score import HoldoutScore
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_run import ImitationRun
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.imitation.recording_plan import RecordingPlan
from whitechapel.train.imitation.student import Student
from whitechapel.train.imports import playerName
from whitechapel.train.run_envs import RunEnvs
from whitechapel.train.run_episode import checkedEpisode
from whitechapel.train.run_name import runName
from whitechapel.train.run_outputs import BEST, LAST, RunOutputs
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult

log = logging.getLogger(__name__)

HOLDOUT = 0.1  # share of each round's decisions kept out of training, to measure the agreement
ROUND_SEEDS = 1_000_000  # each DAgger round's games on seeds of their own, apart from the last round's
EPOCH_PATIENCE = 2  # a round's epochs stop after this many in a row without a gain beyond noise

RoundDone = Callable[[Student, dict[str, Any]], Path]  # a round's network saved; where, for the next to play


def run(request: TrainRequest) -> TrainResult:
    """Copy the run's teacher into its side's network over the rounds, each
    evaluated against the run's eval opponents; returns its checkpoints (the
    best round's, and the last), its rates next to its teacher's, its agreement
    and why its rounds ended. Round 1 copies the request's demonstrations when
    the caller has recorded them already (SharedDemonstrations); otherwise the
    run records them."""
    started = time.time()
    game, config = request.game, request.config
    episode = checkedEpisode(game, config, game.episodes[-1])
    if episode != game.episodes[-1]:
        raise ValueError(f"an imitate run copies whole games ({game.episodes[-1]}), not {episode!r}")
    task = ImitationTask.of(game, config)
    baseline = randomRate(RunEnvs.of(game, config, episode).evaluation, config.side, config.metric, config.evalGames)
    with ExitStack() as resources:
        outputs = RunOutputs.open(resources, request, task.network, runName(config, task.network, episode))
        evaluations = outputs.evaluations(baseline)
        imitation = ImitationRun(game, outputs, evaluations)
        teacherRate = imitation.teacherRate(task.stage.teacher)
        recorded = request.demonstrations if request.demonstrations is not None else record(game, task)
        copied = learn(game, task, recorded, imitation.roundDone)
        outputs.recordStop(copied.stopped)
    return TrainResult(
        outputs.runId,
        outputs.folder / BEST,
        outputs.folder / LAST,
        imitation.bestRate or 0.0,
        baseline,
        evaluations.lastRate,
        tuple(evaluations.evaluations),
        time.time() - started,
        copied.stopped,
        teacherRate,
        copied.agreement,
    )


def record(game: Game, task: ImitationTask) -> Demonstrations:
    """Round 1: the teacher's decisions in its own games against the stage's opponents."""
    stage = task.stage
    log.info(
        f"{stage.name}: recording {stage.decisions:,} decisions of {playerName(stage.teacher)} "
        f"against {', '.join(map(playerName, stage.opponents))}"
    )
    return Demonstrations.record(game, _plan(task, stage.teacher, task.seed), stage.decisions, task.workers)


def learn(game: Game, task: ImitationTask, first: Demonstrations, roundDone: RoundDone) -> ImitationResult:
    """Train the network on the teacher's recorded decisions (round 1), then
    for each later round of the stage let it play its own games, have the
    teacher label its positions, and train on everything recorded so far
    (DAgger, doc/imitation-learning.md); `roundDone` saves each round's network
    and says where it is, for the next round to play.

    The stage's rounds and epochs are caps (early stopping, with the trainer's
    one rule for noise): a round stops after EPOCH_PATIENCE epochs in a row
    that improve on its best neither the agreement nor the critic's error on
    the held-out decisions beyond noise; from round 3 on, the rounds stop at the
    first round (each costs hours) whose agreement on its own positions isn't
    above the round before's beyond noise (round 1's agreement is on the
    teacher's positions, round 2's the first on the network's own)."""
    stage = task.stage
    torch.manual_seed(task.seed)
    student = Student(game, task)
    training, holdout = first.split(HOLDOUT, task.seed)
    del first  # its two parts hold it all: one copy in memory, not two
    epochs = [_trainRound(student, training, holdout, 1)]
    score = student.score(holdout)
    playing = roundDone(student, _meta(stage.name, len(training) + len(holdout), epochs))
    stopped = f"{stage.maxRounds} rounds, the most it copies in"
    for number in range(2, stage.maxRounds + 1):
        plan = _plan(task, str(playing), task.seed + ROUND_SEEDS * (number - 1))
        log.info(f"{stage.name} round {number}/{stage.maxRounds}: recording the network's own games")
        own = Demonstrations.record(game, plan, stage.decisions, task.workers)
        ownTraining, ownHoldout = own.split(HOLDOUT, task.seed + number)
        del own
        training, holdout = training + holdout + ownTraining, ownHoldout  # the last round's held-out moves train now
        del ownTraining
        epochs.append(_trainRound(student, training, holdout, number))
        previous, score = score, student.score(holdout)
        playing = roundDone(student, _meta(stage.name, len(training) + len(holdout), epochs))
        if number >= 3 and not score.agreement.clearlyAbove(previous.agreement):
            stopped = f"round {number} agrees no better than round {number - 1} beyond noise"
            log.info(f"{stage.name}: {stopped}: no more rounds")
            break
    return ImitationResult(score.agreement.value, stopped)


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
            f"{stage.name} round {number}/{stage.maxRounds} epoch {epoch}/{stage.maxEpochs}: {losses.line()}, "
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
    return RecordingPlan(task.side, stage.teacher, player, stage.opponents, stage.keep, seed, task.rewards)


def _meta(stage: str, decisions: int, epochs: list[int]) -> dict[str, Any]:
    """A round's checkpoint record: the decisions it learned from, and the rounds and epochs it trained."""
    return {"stage": stage, "decisions": decisions, "rounds": len(epochs), "epochs": list(epochs)}
