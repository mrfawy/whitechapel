"""Imitation, the warm-up's way to a network (doc/rl-review.md R6.6): a new
network copies a sensible bot, or an earlier league's imported main, from its
recorded games, then the league's
reinforcement learning improves on it. AlphaStar starts its agents the same
way, from a network trained on human games.

The actor learns the teacher's moves (cross-entropy over the legal moves), and
the critic the returns of the teacher's games, so that the first PPO updates
judge moves by a sensible value instead of a random one.
"""

import logging
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.side import Side
from whitechapel.train.device import trainingDevice
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.imports import playerName
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob, inOrder
from whitechapel.train.train_config import TrainConfig

log = logging.getLogger(__name__)

BATCH = 256
LEARNING_RATE = 1e-3
VALUE_WEIGHT = 0.5  # as in PPO's loss
HOLDOUT = 0.1  # share of the decisions kept out of training, to measure the agreement
EVAL_SEED = 60_000_000  # the evaluation games' seeds, apart from the recorded games'


def run(game: Game, task: ImitationTask, out: Path) -> ImitationResult:
    """Record the teacher, train a new network on it, save it at `out`, and
    measure it against the stage's opponents next to the teacher."""
    return learn(game, task, out, record(game, task.stage, task.side, task.seed))


def record(game: Game, stage: ImitationStage, side: Side, seed: int) -> Demonstrations:
    """The teacher's decisions in its games against the stage's opponents."""
    log.info(
        f"{stage.name}: recording {stage.decisions:,} decisions of {playerName(stage.teacher)} "
        f"against {', '.join(map(playerName, stage.opponents))}"
    )
    gamma = game.defaultRewards().gamma(side)
    return Demonstrations.record(game, side, stage, seed, gamma)


def learn(game: Game, task: ImitationTask, out: Path, demonstrations: Demonstrations) -> ImitationResult:
    """Train a new network on the teacher's recorded decisions, save it at
    `out`, and measure it against the stage's opponents next to the teacher."""
    stage, side, seed = task.stage, task.side, task.seed
    torch.manual_seed(seed)
    training, holdout = demonstrations.split(HOLDOUT, seed)
    device = trainingDevice()
    actor, critic = Checkpoint.new(game, side, task.network, {}).networks(game)
    actor, critic = actor.to(device), critic.to(device)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=LEARNING_RATE)
    rng = np.random.default_rng(seed)
    agreed = 0.0
    for epoch in range(1, stage.epochs + 1):
        moveLoss, valueLoss = _trainEpoch(actor, critic, optimizer, training, rng)
        agreed = agreement(actor, holdout)
        log.info(
            f"{stage.name} epoch {epoch}/{stage.epochs}: move loss {moveLoss / len(training):.3f}, "
            f"value loss {valueLoss / len(training):.3f}, agrees with {playerName(stage.teacher)} on {agreed:.1%} "
            "of the held-out moves"
        )
    meta = {"run": stage.name, "stage": stage.name, "decisions": len(demonstrations)}
    Checkpoint.of(side, task.network, actor, critic, meta).save(out)
    rate, teacherRate = _rates(game, stage, side, out)
    log.info(
        f"{stage.name}: the network wins {rate:.0%} against {', '.join(map(playerName, stage.opponents))}, "
        f"{playerName(stage.teacher)} {teacherRate:.0%} ({stage.evalGames} games each)"
    )
    return ImitationResult(rate, teacherRate, agreed, stage.passShare)


def _trainEpoch(
    actor: torch.nn.Module,
    critic: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    training: Demonstrations,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """One pass over the recording: the actor learns the teacher's moves, the
    critic the returns that followed. Returns the summed move and value losses."""
    actor.train()
    critic.train()
    device = next(actor.parameters()).device
    moveLoss = valueLoss = 0.0
    for observations, actions, returns in training.batches(BATCH, rng):
        logits, _ = actor(observations)
        values = critic(observations).squeeze(-1)
        move = functional.cross_entropy(logits, torch.as_tensor(actions, device=device))
        value = functional.mse_loss(values, torch.as_tensor(returns, device=device))
        optimizer.zero_grad()
        (move + VALUE_WEIGHT * value).backward()
        optimizer.step()
        moveLoss += move.item() * len(actions)
        valueLoss += value.item() * len(actions)
    return moveLoss, valueLoss


def agreement(actor: torch.nn.Module, holdout: Demonstrations) -> float:
    """How often the network's likeliest move is the teacher's."""
    actor.eval()
    same = 0
    with torch.no_grad():
        for observations, actions, _ in holdout.batches(BATCH):
            logits, _ = actor(observations)
            same += int((logits.argmax(dim=1).cpu().numpy() == actions).sum())
    return same / max(1, len(holdout))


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
