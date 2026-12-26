"""The ppo objective: the learner (masked PPO, GNN by
default) plays its side against the run's training opponents, which stay
frozen, collects, learns, and is evaluated against its eval opponents every
`evalEvery` decisions of its budget (and once before it learns), until the
budget is spent, its stop flag is raised (train/stop_flag.py) or its patience
runs out: that many evaluations in a row
without a gain beyond noise over the last gain (train/patience.py; 0: the whole
budget). The run drives Tianshou's epochs itself, an epoch the decisions
between two evaluations, and is evaluated as every objective is
(train/run_evaluator.py): one checkpoint per evaluation
(evaluations/<decisions>.pt), best.pt (the best evaluation's) and, with its
telemetry on, each evaluation's games traced (traces/);
last.pt at the end."""

import logging
import time
from contextlib import ExitStack

import torch
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import TensorboardLogger

from thoth.agents.networks import NetworkSpec
from thoth.train.envs import trainingEnvs
from thoth.train.learner import Learner
from thoth.train.patience import Patience
from thoth.train.run_episode import checkedEpisode
from thoth.train.run_evaluator import RunEvaluator
from thoth.train.run_name import runName
from thoth.train.run_outputs import BEST, LAST, RunOutputs
from thoth.train.start_checkpoint import startCheckpoint
from thoth.train.stop_flag import StopFlag
from thoth.train.train_request import TrainRequest
from thoth.train.train_result import TrainResult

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
    torch.manual_seed(config.seed)
    with ExitStack() as resources:
        makeEnv = trainingEnvs(request.game, config, episode, network)
        learner = Learner.build(resources, makeEnv, request, network, start)
        outputs = RunOutputs.open(resources, request, network, runName(config, network, episode))
        evaluator = RunEvaluator.open(outputs, episode)
        stopped = _train(learner, evaluator, outputs)
        outputs.recordStop(stopped)
        result = evaluator.result(time.time() - started, stopped)
        log.info(f"best {config.metric} rate {result.bestRate:.1%} (random {result.randomRate:.1%})")
        outputs.save(LAST, learner.networks, evaluator.evaluations, stopped=stopped)
        log.info(f"saved {outputs.folder / BEST} and {LAST}")
    return result


def _train(learner: Learner, evaluator: RunEvaluator, outputs: RunOutputs) -> str:
    """The start network evaluated, then Tianshou's epochs, each followed by an
    evaluation, until the schedule's epochs are done, the patience runs out or
    the run's stop flag is raised (train/stop_flag.py); why it stopped."""
    config = outputs.request.config
    schedule = config.schedule
    patience, stop = Patience(schedule.patience), StopFlag(outputs.folder)
    trainer = learner.algorithm.create_trainer(_trainerParams(learner, outputs))
    trainer.reset()  # the training envs start their games, the counts start from 0
    decisions = 0  # the learner's decisions so far
    patience.observe(decisions, evaluator.evaluate(decisions, learner.networks))
    for _ in range(schedule.epochs(config.ppo.collectSteps)):
        if patience.exhausted:
            break
        if stop.raised:
            return stop.reason(decisions)
        decisions = trainer.execute_epoch().info_stat.train_step
        patience.observe(decisions, evaluator.evaluate(decisions, learner.networks))
    return patience.stopReason(schedule.budget)


def _trainerParams(learner: Learner, outputs: RunOutputs) -> OnPolicyTrainerParams:
    """Tianshou's training, as the run's config says: an epoch is the decisions
    between two evaluations. Tianshou tests nothing (no test collector): the
    run evaluates, saves its best and stops by itself (`_train`)."""
    config = outputs.request.config
    schedule, rounds = config.schedule, config.ppo.collectSteps
    spacing, evaluations = schedule.epochDecisions(rounds), schedule.epochs(rounds)
    log.info(
        f"trains up to {spacing * evaluations:,} decisions of its budget of {schedule.budget:,}: an evaluation every "
        f"{spacing:,} (whole rounds of {rounds:,}; eval-every {schedule.evalEvery:,}), {evaluations} after the start's"
    )
    return OnPolicyTrainerParams(
        training_collector=learner.collector,
        epoch_num_steps=spacing,
        collection_step_num_env_steps=rounds,
        update_step_num_repetitions=config.ppo.repetitions,
        batch_size=config.ppo.batchSize,
        test_in_training=False,
        logger=TensorboardLogger(outputs.writer, update_interval=1),  # counted in updates, not steps
        verbose=False,
        show_progress=False,
    )
