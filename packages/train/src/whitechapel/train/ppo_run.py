"""The ppo objective (doc/selectors.md): the learner (masked PPO, GNN by
default) plays its side against the run's training opponents, which stay
frozen, collects, learns, and is evaluated against its eval opponents every
`evalEvery` decisions of its budget (and once before it learns), until the
budget is spent or its patience runs out: that many evaluations in a row
without a gain beyond noise over the last gain (train/patience.py; 0: the whole
budget). Its checkpoints: best.pt (the best evaluation), last.pt, and one
per evaluation (evaluations/<decisions>.pt); with its telemetry on, each
evaluation's games are traced too (traces/, doc/telemetry.md)."""

import logging
import time
from contextlib import ExitStack

import torch
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import TensorboardLogger

from whitechapel.agents.networks import NetworkSpec
from whitechapel.train.envs import randomRate
from whitechapel.train.evaluation_checkpoints import EvaluationCheckpoints
from whitechapel.train.evaluation_listener import EvaluationListener
from whitechapel.train.evaluation_log import EvaluationLog
from whitechapel.train.evaluation_traces import EvaluationTraces
from whitechapel.train.evaluation_tracker import EvaluationTracker
from whitechapel.train.learner import Learner
from whitechapel.train.patience import Patience
from whitechapel.train.run_envs import RunEnvs
from whitechapel.train.run_episode import checkedEpisode
from whitechapel.train.run_name import runName
from whitechapel.train.run_outputs import BEST, LAST, RunOutputs
from whitechapel.train.start_checkpoint import startCheckpoint
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult

log = logging.getLogger(__name__)


def run(request: TrainRequest) -> TrainResult:
    """Train `config.side` by PPO against the config's frozen training opponents,
    evaluated against its eval opponents; returns the run's checkpoints, rates
    and why it stopped. Every env, worker and writer it opens is closed when it
    ends, also on an error."""
    started = time.time()
    config = request.config
    episode = checkedEpisode(request.game, config, request.game.episodes[0])
    start = startCheckpoint(config)
    network = start.network if start is not None else config.network or NetworkSpec()
    envs = RunEnvs.of(request.game, config, episode)
    torch.manual_seed(config.seed)
    baseline = _baseline(envs, config)
    with ExitStack() as resources:
        learner = Learner.build(resources, envs, request, network, start)
        outputs = RunOutputs.open(resources, request, network, runName(config, network, episode))
        evaluations = outputs.evaluations(baseline)
        listeners = _evaluationListeners(learner, outputs, evaluations)
        tracker = EvaluationTracker(learner.testEnvs, evaluations, Patience(config.schedule.patience), listeners)
        bestRate = learner.algorithm.run_training(_trainerParams(learner, tracker, outputs)).best_score
        stopped = tracker.patience.stopReason(config.schedule.budget)
        outputs.recordStop(stopped)
        log.info(f"best {config.metric} rate {bestRate:.1%} (random {baseline:.1%})")
        outputs.save(LAST, (learner.actor, learner.critic), evaluations, stopped=stopped)
        log.info(f"saved {outputs.folder / BEST} and {LAST}")
    return TrainResult(
        outputs.runId,
        outputs.folder / BEST,
        outputs.folder / LAST,
        bestRate,
        baseline,
        evaluations.lastRate,
        tuple(evaluations.evaluations),
        time.time() - started,
        stopped,
    )


def _baseline(envs: RunEnvs, config: TrainConfig) -> float:
    """A random learner's rate against the same eval opponents: what the run's rates are read against."""
    baseline = randomRate(envs.evaluation, config.side, config.metric, config.evalGames)
    log.info(
        f"a random {config.side.value} has a {config.metric} rate of {baseline:.1%} against "
        + ", ".join(opponent.label for opponent in config.evaluated)
    )
    return baseline


def _evaluationListeners(learner: Learner, outputs: RunOutputs, log: EvaluationLog) -> list[EvaluationListener]:
    """What each evaluation leaves besides its rates: its network's checkpoint, and its traces when telemetry is on."""
    checkpoints = EvaluationCheckpoints(outputs, (learner.actor, learner.critic), log)
    if not outputs.request.config.telemetry:
        return [checkpoints]
    return [checkpoints, EvaluationTraces(learner.testEnvs, outputs)]


def _trainerParams(learner: Learner, tracker: EvaluationTracker, outputs: RunOutputs) -> OnPolicyTrainerParams:
    """Tianshou's training loop for the run, as its config says."""
    config = outputs.request.config
    schedule, rounds = config.schedule, config.ppo.collectSteps
    spacing, evaluations = schedule.epochDecisions(rounds), schedule.epochs(rounds)
    log.info(
        f"trains up to {spacing * evaluations:,} decisions of its budget of {schedule.budget:,}: an evaluation every "
        f"{spacing:,} (whole rounds of {rounds:,}; eval-every {schedule.evalEvery:,}), {evaluations} after the start's"
    )
    return OnPolicyTrainerParams(
        training_collector=learner.collector,
        test_collector=learner.testCollector,
        test_step_num_episodes=config.evalGames,
        test_fn=tracker.beforeTest,
        compute_score_fn=tracker.evaluate,
        save_best_fn=lambda _: outputs.save(BEST, (learner.actor, learner.critic), tracker.log),
        stop_fn=tracker.stop,
        # a budget of 0 trains nothing: the run's first evaluation, of its start network, is its only one
        max_epochs=schedule.epochs(config.ppo.collectSteps),
        epoch_num_steps=schedule.epochDecisions(config.ppo.collectSteps),
        collection_step_num_env_steps=config.ppo.collectSteps,
        update_step_num_repetitions=config.ppo.repetitions,
        batch_size=config.ppo.batchSize,
        test_in_training=False,
        logger=TensorboardLogger(outputs.writer, update_interval=1),  # counted in updates, not steps
        verbose=False,
        show_progress=False,
    )
