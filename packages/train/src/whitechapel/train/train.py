"""Train one population against a frozen opponent: the training run that the
warm-up and the league are made of (doc/rl-review.md R6.1). By hand: `make train`
runs the one packages/train/config/train.toml describes (its log: training/logs/train.log), and
`make train ARGS="--population player.police"` changes a flag for one run.

The learner (masked PPO, GNN by default) is a player of `--population` of
`--game` (core/population.py: an asymmetric game's population plays its one
seat, a symmetric game's both, in turn); the opponent is any policy (the game's
bots by name, or a checkpoint), made for the other seat, and stays frozen. The
game's env runs what the learner's observation and the opponent read, and no
more (Whitechapel's police belief: ~12x slower).

Pass check, on `--metric` (the learner's win rate, or one of the game's own rates),
over `--eval-episodes` games an evaluation (0: no evaluations, no pass check: the
run trains its whole budget, as a league's runs do, which the league judges itself):
  default     beat a random learner of the same side, against the same
              opponent, by `--target` points
  --pass-at   reach an absolute rate instead (e.g. a scripted bot's rate)

`--init <checkpoint>` starts from a saved network's actor and critic (and takes
the network shape from it), as each warm-up stage starts from the previous one.

Each run has a name, e.g. player.jack-vs-heuristic-gnn3-night-<time>, used for:
  training/logs/tb/<run>/        TensorBoard: Tianshou's train/test/update curves,
                                 eval/<metric>_rate and eval/random_<metric>_rate,
                                 the run's config (PPO's settings too) as text
  training/checkpoints/<run>/    best.pt (best evaluation rate), last.pt
The console gets one line per epoch. Watch a checkpoint play: jack (or police) in packages/ui/config/play.toml.
"""

import argparse
import functools
import logging
import time
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import TensorboardLogger

from whitechapel.agents import makePolicy
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.paths import checkpointPath
from whitechapel.agents.spec import isCheckpoint
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.population import population, populationsOf
from whitechapel.train import paths
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.envs import EnvFactory, envFactory, randomRate
from whitechapel.train.evaluation_tracker import EvaluationTracker
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.learner import Learner
from whitechapel.train.network_options import addNetworkOptions, networkSpecOf
from whitechapel.train.pass_bar import PassBar
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.run_outputs import BEST, LAST, RunOutputs
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    args = parseArgs(game, argv)
    try:
        config = configOf(game, args)
        seats = config.population.opponents(game).seats
        opponents = PolicyMix.of(functools.partial(makePolicy, game), seats, [args.opponent], [1.0])
        with logToFile(paths.LOGS / "train.log"):
            run(TrainRequest(game=game, config=config, opponents=opponents))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def parseArgs(game: Game, argv: list[str] | None = None) -> argparse.Namespace:
    """The training command's options: the game's choices (population, opponent,
    episode, metric), then the options of TrainConfig, PPO's settings, the
    game's rewards and the new network."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    names = [players.name for players in populationsOf(game)]
    p.add_argument("--population", choices=names, default=names[0], help="the learner")
    bots = "; ".join(f"{side.value}: {', '.join(POLICIES.names(side))}" for side in game.sides)
    p.add_argument(
        "--opponent",
        default=TrainConfig.opponentLabel,
        help=f"the opponent's policy, for the other seat: a name ({bots}) or a checkpoint .pt",
    )
    p.add_argument(
        "--episode", choices=game.episodes, default=game.episodes[0], help="what an episode is, shortest first"
    )
    p.add_argument("--metric", choices=game.metrics, default=WIN, help="the rate the learner is measured by")
    addOptions(p, TrainConfig)
    addOptions(p, PPOConfig)
    addOptions(p, type(game.defaultRewards()))
    addNetworkOptions(p, "the new player's")
    return parseWithConfig(p, argv)


def configOf(game: Game, args: argparse.Namespace) -> TrainConfig:
    """The TrainConfig the command line asks for."""
    rewards = game.defaultRewards()
    return TrainConfig(
        population=population(game, args.population),
        opponentLabel=args.opponent,
        episode=args.episode,
        metric=args.metric,
        rewards=replace(rewards, **optionsOf(type(rewards), args)),
        network=None if args.init else networkSpecOf(args),  # a checkpoint brings its own network
        ppo=PPOConfig(**optionsOf(PPOConfig, args)),
        **optionsOf(TrainConfig, args),
    )


def runName(config: TrainConfig, network: NetworkSpec, episode: str) -> str:
    """e.g. player.jack-vs-heuristic-gnn3-night-<time>; an opponent checkpoint by its run
    folder, and a learning rate other than PPO's default after the shape."""
    label = config.opponentLabel
    against = Path(label).parent.name if isCheckpoint(label) else label
    name = f"{config.population.name}-vs-{against}-{network.label}-{episode}"
    if config.fixedSeed is not None:
        name += f"-fixed{config.fixedSeed}"
    if config.init:
        name += "-init"
    if config.ppo.learningRate != PPOConfig().learningRate:
        name += f"-lr{config.ppo.learningRate:g}"
    return f"{name}-{datetime.now():%Y%m%d-%H%M%S}"


def startCheckpoint(config: TrainConfig) -> Checkpoint | None:
    """The checkpoint to start from (init), checked to be the learner's population's."""
    if not config.init:
        return None
    checkpoint = Checkpoint.load(checkpointPath(config.init))
    if checkpoint.population != config.population.name:
        raise ValueError(f"{config.init} is {checkpoint.population}'s; this run trains {config.population.name}")
    return checkpoint


def run(request: TrainRequest) -> TrainResult:
    """Train `config.population` against the request's frozen opponents; returns
    the run's checkpoints and, unless its `evalEpisodes` is 0, its evaluations.
    Every env, worker and writer it opens is closed when it ends, also on an error."""
    started = time.time()
    config = request.config
    episode = _checkedEpisode(request.game, config)
    init = startCheckpoint(config)
    network = init.network if init is not None else config.network or NetworkSpec()
    settings = EnvSettings(episode, config.fixedSeed, config.rewards)
    makeEnv = envFactory(request.game, config.population, request.opponents, settings)
    torch.manual_seed(config.seed)
    bar = _passBar(makeEnv, request, episode) if config.evalEpisodes else None
    with ExitStack() as resources:
        learner = Learner.build(resources, makeEnv, request, network, init)
        runId = (request.runPrefix + "-" if request.runPrefix else "") + runName(config, network, episode)
        outputs = RunOutputs.open(resources, request, network, runId)
        evaluation = _evaluation(learner, outputs, bar)
        learner.algorithm.run_training(_trainerParams(learner, outputs, evaluation))
        outputs.save(LAST, learner, evaluation)
        log.info(f"saved {outputs.folder / LAST}" + (f" and {BEST}" if evaluation is not None else ""))
    evaluated = evaluation.result(outputs.folder / BEST) if evaluation is not None else None
    return TrainResult(runId, outputs.folder / LAST, evaluated, time.time() - started)


def _checkedEpisode(game: Game, config: TrainConfig) -> str:
    """The run's episode (the game's first by default), and its metric, checked to be the game's."""
    episode = config.episode or game.episodes[0]
    if episode not in game.episodes or config.metric not in game.metrics:
        raise ValueError(
            f"{game.name} has the episodes {', '.join(game.episodes)} and the metrics {', '.join(game.metrics)}, "
            f"not {episode!r} and {config.metric!r}"
        )
    return episode


def _passBar(makeEnv: EnvFactory, request: TrainRequest, episode: str) -> PassBar:
    """What the run is judged by: a random learner's rate against the same
    opponent, and the pass mark (the config's, or that plus its target)."""
    config = request.config
    baseline = randomRate(makeEnv, config.metric, config.evalEpisodes)
    passAt = config.passAt if config.passAt is not None else baseline + config.target
    log.info(
        f"a random {config.population.name} has a {config.metric} rate of {baseline:.1%} against "
        f"{request.opponents.name} ({episode}); pass at {passAt:.1%}"
    )
    return PassBar(config.metric, baseline, passAt)


def _evaluation(learner: Learner, outputs: RunOutputs, bar: PassBar | None) -> EvaluationTracker | None:
    """The run's evaluations, on its test envs; none for a run without them."""
    if bar is None or learner.testEnvs is None:
        return None
    outputs.recordBaseline(bar)
    return EvaluationTracker(learner.testEnvs, outputs.writer, bar)


def _trainerParams(
    learner: Learner, outputs: RunOutputs, evaluation: EvaluationTracker | None
) -> OnPolicyTrainerParams:
    """Tianshou's training loop for the run, as its config says."""
    config = outputs.request.config
    return OnPolicyTrainerParams(
        training_collector=learner.collector,
        # a budget of 0 trains nothing: the run's first evaluation, of its start network, is its only one
        max_epochs=max(1, config.decisions // config.epoch) if config.decisions > 0 else 0,
        epoch_num_steps=config.epoch,
        collection_step_num_env_steps=config.ppo.collectSteps,
        update_step_num_repetitions=config.ppo.repetitions,
        batch_size=config.ppo.batchSize,
        test_in_training=False,
        logger=TensorboardLogger(outputs.writer, update_interval=1),  # counted in updates, not steps
        verbose=False,
        show_progress=False,
        **_testParams(learner, outputs, evaluation),
    )


def _testParams(learner: Learner, outputs: RunOutputs, evaluation: EvaluationTracker | None) -> dict[str, Any]:
    """Tianshou's evaluation settings: its test envs, the evaluation's hooks, the
    best checkpoint and, unless the run trains its whole budget, the pass check
    that stops it; none for a run without evaluations."""
    if evaluation is None:
        return {}
    config = outputs.request.config
    return {
        "test_collector": learner.testCollector,
        "test_step_num_episodes": config.evalEpisodes,
        "test_fn": evaluation.beforeTest,
        "compute_score_fn": evaluation.evaluate,
        "save_best_fn": lambda _: outputs.save(BEST, learner, evaluation),
        "stop_fn": None if config.fullBudget else evaluation.bar.passed,
    }


if __name__ == "__main__":
    main()
