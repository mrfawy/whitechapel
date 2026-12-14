"""Imitation, the warm-up's way to a network (doc/rl-review.md R6.6,
doc/imitation-learning.md): a new network copies a teacher (a sensible bot, an
earlier league's imported main, or a privileged bot that sees what the side
can't), then the league's reinforcement learning improves on it. AlphaStar
starts its agents the same way, from a network trained on human games.

Round 1 records the teacher's own games (behavioural cloning). Each later
round of the stage (DAgger) records the network's own games, labelled with
what the teacher would have done, and trains on everything recorded so far.
The actor learns the teacher's labels (cross-entropy over the legal moves),
the critic the returns of the games played (the network's own, once it has
played), so that the first PPO updates judge moves by a sensible value.
"""

import logging
from pathlib import Path

import torch

from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.side import Side
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.imitation.recording_plan import RecordingPlan
from whitechapel.train.imitation.student import Student
from whitechapel.train.imports import playerName
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob, inOrder
from whitechapel.train.train_config import TrainConfig

log = logging.getLogger(__name__)

HOLDOUT = 0.1  # share of each round's decisions kept out of training, to measure the agreement
EVAL_SEED = 60_000_000  # the evaluation games' seeds, apart from the recorded games'
ROUND_SEEDS = 1_000_000  # each DAgger round's games on seeds of their own, apart from the last round's


def run(game: Game, task: ImitationTask, out: Path) -> ImitationResult:
    """Record the teacher, train a new network on it (and on its own games,
    over the stage's rounds), save it at `out`, and measure it against the
    stage's opponents next to the teacher."""
    return learn(game, task, out, record(game, task.stage, task.side, task.seed))


def record(game: Game, stage: ImitationStage, side: Side, seed: int) -> Demonstrations:
    """Round 1: the teacher's decisions in its own games against the stage's opponents."""
    log.info(
        f"{stage.name}: recording {stage.decisions:,} decisions of {playerName(stage.teacher)} "
        f"against {', '.join(map(playerName, stage.opponents))}"
    )
    return Demonstrations.record(game, _plan(game, stage, side, stage.teacher, seed), stage.decisions, TrainConfig.envs)


def learn(game: Game, task: ImitationTask, out: Path, first: Demonstrations) -> ImitationResult:
    """Train a new network on the teacher's recorded decisions (round 1), then
    for each later round of the stage let it play its own games, have the
    teacher label its positions, and train on everything recorded so far
    (DAgger, doc/imitation-learning.md). Save it at `out`, and measure it
    against the stage's opponents next to the teacher.

    Only the finished network is saved at `out`: a network there is a finished
    warm-up (Curriculum), so the student that plays a round is saved next to it
    (`<name>-student.pt`) and removed at the end."""
    stage, side = task.stage, task.side
    torch.manual_seed(task.seed)
    student = Student(game, task)
    training, holdout = first.split(HOLDOUT, task.seed)
    del first  # its two parts hold it all: one copy in memory, not two
    agreed = _trainRound(student, training, holdout, 1)
    playing = out.with_name(f"{out.stem}-student.pt")
    for number in range(2, stage.rounds + 1):
        student.save(playing, _meta(stage, len(training) + len(holdout)))
        plan = _plan(game, stage, side, str(playing), task.seed + ROUND_SEEDS * (number - 1))
        log.info(f"{stage.name} round {number}/{stage.rounds}: recording the network's own games")
        ownTraining, ownHoldout = Demonstrations.record(game, plan, stage.decisions, TrainConfig.envs).split(
            HOLDOUT, task.seed + number
        )
        training, holdout = training + holdout + ownTraining, ownHoldout  # the last round's held-out moves train now
        del ownTraining
        agreed = _trainRound(student, training, holdout, number)
    student.save(out, _meta(stage, len(training) + len(holdout)))
    playing.unlink(missing_ok=True)
    rate, teacherRate = _rates(game, stage, side, out)
    log.info(
        f"{stage.name}: the network wins {rate:.0%} against {', '.join(map(playerName, stage.opponents))}, "
        f"{playerName(stage.teacher)} {teacherRate:.0%} ({stage.evalGames} games each)"
    )
    return ImitationResult(rate, teacherRate, agreed, stage.passShare)


def _trainRound(student: Student, training: Demonstrations, holdout: Demonstrations, number: int) -> float:
    """The stage's epochs over `training`; returns the agreement on `holdout`
    (from round 2 on, the network's own latest positions)."""
    stage = student.task.stage
    agreed = 0.0
    for epoch in range(1, stage.epochs + 1):
        moveLoss, valueLoss = student.trainEpoch(training)
        agreed = student.agreement(holdout)
        log.info(
            f"{stage.name} round {number}/{stage.rounds} epoch {epoch}/{stage.epochs}: move loss {moveLoss:.3f}, "
            f"value loss {valueLoss:.3f}, agrees with {playerName(stage.teacher)} on {agreed:.1%} "
            "of the held-out moves"
        )
    return agreed


def _plan(game: Game, stage: ImitationStage, side: Side, player: str, seed: int) -> RecordingPlan:
    """The stage's recording with `player` playing the side, labelled by its teacher."""
    gamma = game.defaultRewards().gamma(side)
    return RecordingPlan(side, stage.teacher, player, stage.opponents, stage.keep, gamma, seed)


def _meta(stage: ImitationStage, decisions: int) -> dict:
    return {"run": stage.name, "stage": stage.name, "decisions": decisions, "rounds": stage.rounds}


def _rates(game: Game, stage: ImitationStage, side: Side, network: Path) -> tuple[float, float]:
    """The network's and the teacher's win rates against the stage's opponents
    (an even share of games each), on the same games, played in parallel."""
    jobs = {}
    for i, opponent in enumerate(stage.opponents):
        seed = EVAL_SEED + 10_000 * i
        for player in (str(network), stage.teacher):
            jobs[MatchJob(*inOrder(side, game.sides[0], player, opponent), stage.evalGames, seed)] = player
    won = {str(network): 0.0, stage.teacher: 0.0}
    for job, result in matches.playJobs(game, list(jobs), TrainConfig.envs):
        won[jobs[job]] += result.rate(WIN, side) / len(stage.opponents)
    return won[str(network)], won[stage.teacher]
