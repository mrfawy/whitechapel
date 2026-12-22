"""Imitation, the warm-up's way to a network (doc/rl-review.md R6.6,
doc/imitation-learning.md): a new network copies a teacher, whatever policy
the config names (a scripted bot or a checkpoint), then the league's
reinforcement learning improves on it. AlphaStar
starts its agents the same way, from a network trained on human games.

Round 1 records the teacher's own games (behavioural cloning). Each later
round of the stage (DAgger) records the network's own games, labelled with
what the teacher would have done, and trains on everything recorded so far.
A round saves what the next needs and ends (`runRound`), so the rounds can be
judged one by one (the research loop's crew) or by the stage's own rule (`run`).
The actor learns the teacher's labels (cross-entropy over the legal moves),
the critic the returns of the games played (the network's own, once it has
played), so that the first PPO updates judge moves by a sensible value.
"""

import logging
from pathlib import Path

import torch

from whitechapel.core.game import Game
from whitechapel.core.population import Population
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.holdout_score import HoldoutScore
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.imitation.recording_plan import RecordingPlan
from whitechapel.train.imitation.round_record import RoundRecord
from whitechapel.train.imitation.student import Student
from whitechapel.train.imitation.warm_up_rounds import WarmUpRounds
from whitechapel.train.imports import playerName
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob, seated, seatings, shareOf
from whitechapel.train.train_config import TrainConfig

log = logging.getLogger(__name__)

HOLDOUT = 0.1  # share of each round's decisions kept out of training, to measure the agreement
EVAL_SEED = 60_000_000  # the evaluation games' seeds, apart from the recorded games'
ROUND_SEEDS = 1_000_000  # each DAgger round's games on seeds of their own, apart from the last round's
EPOCH_PATIENCE = 2  # a round's epochs stop after this many in a row without a gain beyond noise
MEASURED_FROM = 3  # the first round whose agreement can be compared with one on the network's own positions


def run(game: Game, task: ImitationTask, out: Path) -> ImitationResult:
    """The whole warm-up in one go: its rounds (from wherever earlier ones
    stopped) until the stage's rule ends them, then the network at `out`,
    measured against the stage's opponents next to the teacher."""
    return learn(game, task, out, None)


def record(game: Game, stage: ImitationStage, population: Population, seed: int) -> Demonstrations:
    """Round 1: the teacher's decisions in its own games against the stage's opponents."""
    log.info(
        f"{stage.name}: recording {stage.decisions:,} decisions of {playerName(stage.teacher)} "
        f"against {', '.join(map(playerName, stage.opponents))}"
    )
    plan = _plan(game, stage, population, stage.teacher, seed)
    return Demonstrations.record(game, plan, stage.decisions, TrainConfig.envs)


def learn(game: Game, task: ImitationTask, out: Path, first: Demonstrations | None) -> ImitationResult:
    """The rounds the stage's rule allows, then `finish`: round 1 trains on the
    teacher's recorded decisions (`first`, or recorded now), each later round
    lets the network play its own games, has the teacher label its positions,
    and trains on everything recorded so far (DAgger, doc/imitation-learning.md).
    Each round leaves what the next needs in `roundsOf(out)`, so an interrupted
    warm-up goes on from its last finished round."""
    rounds = roundsOf(out)
    while not roundsOver(task.stage, rounds.records()):
        runRound(game, task, rounds, first if not rounds.records() else None)
    return finish(game, task, rounds, out)


def roundsOf(out: Path) -> WarmUpRounds:
    """Where the warm-up whose network goes to `out` keeps its rounds."""
    return WarmUpRounds(out.with_name(f"{out.stem}-rounds"))


def roundsOver(stage: ImitationStage, records: list[RoundRecord]) -> bool:
    """Whether the stage's rule ends the rounds (both are caps, early
    stopping with the trainer's one rule for noise): at its most rounds, or from
    round 3 on at the first round (each costs hours) whose agreement on its own
    positions isn't above the round before's beyond noise (round 1's agreement
    is on the teacher's positions, round 2's the first on the network's own)."""
    if not records:
        return False
    if len(records) >= stage.maxRounds:
        return True
    return len(records) >= MEASURED_FROM and not records[-1].agreement.clearlyAbove(records[-2].agreement)


def runRound(game: Game, task: ImitationTask, rounds: WarmUpRounds, first: Demonstrations | None = None) -> RoundRecord:
    """The warm-up's next round, from what the earlier ones left in `rounds`
    (round 1: the teacher's recording, `first` or recorded now), saved there
    for the next: its student, every decision recorded so far, and its record.
    A round's epochs stop after EPOCH_PATIENCE in a row that improve on its best
    neither the agreement nor the critic's error on the held-out decisions
    beyond noise."""
    stage, number = task.stage, len(rounds.records()) + 1
    torch.manual_seed(task.seed + number)
    if number == 1:
        student = Student(game, task)
        recorded = first if first is not None else record(game, stage, task.population, task.seed)
        training, holdout = recorded.split(HOLDOUT, task.seed)
        del recorded, first  # its two parts hold it all: one copy in memory, not two
    else:
        student = Student(game, task, rounds.student)
        training, holdout = rounds.recordings()
        plan = _plan(game, stage, task.population, str(rounds.student), task.seed + ROUND_SEEDS * (number - 1))
        log.info(f"{stage.name} round {number}/{stage.maxRounds}: recording the network's own games")
        own = Demonstrations.record(game, plan, stage.decisions, TrainConfig.envs)
        ownTraining, ownHoldout = own.split(HOLDOUT, task.seed + number)
        training, holdout = training + holdout + ownTraining, ownHoldout  # the last round's held-out moves train now
    epochs = _trainRound(student, training, holdout, number)
    score = student.score(holdout)
    entry = RoundRecord(number, epochs, len(training) + len(holdout), int(score.agreed.sum()), len(score.agreed))
    student.save(rounds.student, _meta(stage, entry.decisions, [*(r.epochs for r in rounds.records()), epochs]))
    rounds.keep(training, holdout, entry)
    log.info(f"{stage.name} round {number}: agrees with {playerName(stage.teacher)} on {score.agreement.value:.1%}")
    return entry


def finish(game: Game, task: ImitationTask, rounds: WarmUpRounds, out: Path) -> ImitationResult:
    """The last round's network at `out` (a network there is a finished warm-up,
    Curriculum), measured against the stage's opponents next to the teacher;
    the rounds' folder goes."""
    records, stage = rounds.records(), task.stage
    if not records:
        raise ValueError(f"{stage.name} has no finished round to finish from")
    Student(game, task, rounds.student).save(out, _meta(stage, records[-1].decisions, [r.epochs for r in records]))
    rounds.clear()
    rate, teacherRate = _rates(game, stage, task.population, out)
    log.info(
        f"{stage.name}: the network wins {rate:.0%} against {', '.join(map(playerName, stage.opponents))}, "
        f"{playerName(stage.teacher)} {teacherRate:.0%} ({stage.evalGames} games each)"
    )
    return ImitationResult(rate, teacherRate, records[-1].agreement.value, stage.passShare)


def _trainRound(student: Student, training: Demonstrations, holdout: Demonstrations, number: int) -> int:
    """Up to the stage's epochs over `training`, stopping after EPOCH_PATIENCE
    in a row that improve on the best neither beyond noise (HoldoutScore);
    returns the epochs trained."""
    stage = student.task.stage
    best: HoldoutScore | None = None
    stale = 0  # epochs in a row without a gain
    for epoch in range(1, stage.maxEpochs + 1):
        moveLoss, valueLoss = student.trainEpoch(training)
        score = student.score(holdout)
        log.info(
            f"{stage.name} round {number}/{stage.maxRounds} epoch {epoch}/{stage.maxEpochs}: move loss {moveLoss:.3f}, "
            f"value loss {valueLoss:.3f}, agrees with {playerName(stage.teacher)} on {score.agreement.value:.1%} "
            f"of the held-out moves (critic's error there {score.valueLoss:.3f})"
        )
        stale = stale + 1 if best is not None and not score.improvesOn(best) else 0
        if stale == EPOCH_PATIENCE:
            log.info(f"{stage.name} round {number}: {stale} epochs without a gain beyond noise, its epochs stop")
            return epoch
        best = score if best is None else best.bestOf(score)
    return stage.maxEpochs


def _plan(game: Game, stage: ImitationStage, population: Population, player: str, seed: int) -> RecordingPlan:
    """The stage's recording with `player` playing the population's seats, labelled by its teacher."""
    gamma = game.defaultRewards().gamma(population.seats[0])
    return RecordingPlan(population, stage.teacher, player, stage.opponents, stage.keep, gamma, seed)


def _meta(stage: ImitationStage, decisions: int, epochs: list[int]) -> dict:
    """The checkpoint's record: the decisions it learned from, and the rounds and epochs it trained."""
    return {"run": stage.name, "stage": stage.name, "decisions": decisions, "rounds": len(epochs), "epochs": epochs}


def _rates(game: Game, stage: ImitationStage, population: Population, network: Path) -> tuple[float, float]:
    """The network's and the teacher's win rates against the stage's opponents
    (an even share of games each, from every seat the population plays), on the
    same games, played in parallel."""
    jobs = {}
    ways = seatings(game, population)
    for i, opponent in enumerate(stage.opponents):
        seed = EVAL_SEED + 10_000 * i
        for player in (str(network), stage.teacher):
            for k, first in enumerate(ways):
                games = shareOf(stage.evalGames, len(ways), k)
                jobs[MatchJob(*seated(player, opponent, mineFirst=first), games, seed)] = (player, first)
    won = {str(network): 0.0, stage.teacher: 0.0}
    for job, result in matches.playJobs(game, list(jobs), TrainConfig.envs):
        player, first = jobs[job]
        seat = game.sides[0] if first else game.sides[1]
        won[player] += result.winsOf(seat) / (stage.evalGames * len(stage.opponents))
    return won[str(network)], won[stage.teacher]
