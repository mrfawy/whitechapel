"""Train one side against frozen opponents: the training run that the league
and the experiments are made of (doc/rl-review.md R6.1, doc/experiments.md).
By hand: `make train` runs the one packages/train/config/train.toml describes
(its log: training/logs/train.log), `make train ARGS="--side police"` changes a
flag for one run, and `make train ARGS="--config <file>"` runs another file's
(an experiment's run: packages/train/config/experiments/).

The learner (masked PPO, GNN by default) plays `--side` of `--game` against
`--training-opponents`, one drawn per game by weight (each spec[:weight]: the
game's bots by name, or a checkpoint; `--opponent X` is short for one), which
stay frozen. Its evaluations play `--eval-opponents` the same way (the training
opponents when none are given). The game's env runs what the learner's
observation and the opponents read, and no more (Whitechapel's police belief:
~12x slower).

Pass check, on `--metric` (the learner's win rate, or one of the game's own rates):
  default     beat a random learner of the same side, against the same
              eval opponents, by `--target` points
  --pass-at   reach an absolute rate instead (e.g. a scripted bot's rate)

`--init <checkpoint>` starts from a saved network's actor and critic (and takes
the network shape from it), as each warm-up stage starts from the previous one.

An actor with auxiliary heads (--actor-auxiliary, on a side whose game declares
targets; doc/auxiliary-heads.md) also learns what its side can't see: after
each PPO update, the auxiliary step (--auxiliary-passes, ...) trains its heads
on the same decisions, logged as update/auxiliary/<target>/... in TensorBoard.

Each run has a name, e.g. jack-vs-heuristic-gnn3-night-<time> (after
`--run-label` and a dash, when it has one), used for:
  training/logs/tb/<run>/        TensorBoard: Tianshou's train/test/update curves,
                                 eval/<metric>_rate (every eval opponent's games),
                                 eval/<opponent>/<metric>_rate (each one's) and
                                 eval/random_<metric>_rate, the run's config (PPO's
                                 settings too) as text
  training/checkpoints/<run>/    best.pt (best evaluation rate), last.pt
The console gets one line per epoch. Watch a checkpoint play: jack (or police) in packages/ui/config/play.toml.
"""

import argparse
import logging
import time
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import TensorboardLogger

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.paths import checkpointPath
from whitechapel.agents.spec import isCheckpoint
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.policy_registry import POLICIES
from whitechapel.train import paths
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.envs import EnvFactory, randomRate
from whitechapel.train.evaluation_tracker import EvaluationTracker
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.learner import Learner
from whitechapel.train.network_options import addNetworkOptions, networkSpecOf
from whitechapel.train.pass_bar import PassBar
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.run_envs import RunEnvs
from whitechapel.train.run_outputs import BEST, LAST, RunOutputs
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult
from whitechapel.train.weighted_opponent import WeightedOpponent

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    args = parseArgs(game, argv)
    try:
        config = configOf(game, args)
        with logToFile(paths.LOGS / "train.log"):
            run(TrainRequest(game=game, config=config))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def parseArgs(game: Game, argv: list[str] | None = None) -> argparse.Namespace:
    """The training command's options: the game's choices (side, opponents,
    episode, metric), then the options of TrainConfig, PPO's settings, the
    auxiliary step's (--auxiliary-..., for an actor with auxiliary heads), the
    game's rewards and the new network."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    sides = [s.value for s in game.sides]
    p.add_argument("--side", choices=sides, default=sides[0], help="the learner")
    bots = "; ".join(f"{side.value}: {', '.join(POLICIES.names(side))}" for side in game.sides)
    p.add_argument(
        "--training-opponents",
        nargs="*",
        default=None,
        metavar="SPEC[:WEIGHT]",
        help=f"the other side's policies it trains against, one drawn per game by weight (even when left out): "
        f"each a name ({bots}) or a checkpoint .pt; random by default",
    )
    p.add_argument("--opponent", default=None, help="short for one training opponent")
    p.add_argument(
        "--eval-opponents",
        nargs="*",
        default=[],
        metavar="SPEC[:WEIGHT]",
        help="the policies its evaluations play, as the training opponents (none: the training opponents)",
    )
    p.add_argument(
        "--episode", choices=game.episodes, default=game.episodes[0], help="what an episode is, shortest first"
    )
    p.add_argument("--metric", choices=game.metrics, default=WIN, help="the rate the learner is measured by")
    addOptions(p, TrainConfig)
    addOptions(p, PPOConfig)
    addOptions(p, AuxiliaryConfig, prefix=AuxiliaryConfig.table)
    addOptions(p, type(game.defaultRewards()))
    addNetworkOptions(p, "the new player's")
    return parseWithConfig(p, argv)


def configOf(game: Game, args: argparse.Namespace) -> TrainConfig:
    """The TrainConfig the command line asks for."""
    rewards = game.defaultRewards()
    return TrainConfig(
        side=game.side(args.side),
        trainingOpponents=trainingOpponentsOf(args),
        evalOpponents=tuple(WeightedOpponent.parse(text) for text in args.eval_opponents),
        episode=args.episode,
        metric=args.metric,
        rewards=replace(rewards, **optionsOf(type(rewards), args)),
        network=None if args.init else networkSpecOf(args),  # a checkpoint brings its own network
        ppo=PPOConfig(**optionsOf(PPOConfig, args)),
        auxiliary=AuxiliaryConfig(**optionsOf(AuxiliaryConfig, args, prefix=AuxiliaryConfig.table)),
        **optionsOf(TrainConfig, args),
    )


def trainingOpponentsOf(args: argparse.Namespace) -> tuple[WeightedOpponent, ...]:
    """The training opponents the command line names: --training-opponents, or
    the one --opponent, or TrainConfig's default."""
    if args.training_opponents is not None and args.opponent is not None:
        raise ValueError("--opponent is short for one --training-opponents: give one or the other")
    if args.training_opponents is not None:
        return tuple(WeightedOpponent.parse(text) for text in args.training_opponents)
    if args.opponent is not None:
        return (WeightedOpponent.parse(args.opponent),)
    return TrainConfig.trainingOpponents


def runName(config: TrainConfig, network: NetworkSpec, episode: str) -> str:
    """e.g. jack-vs-heuristic-gnn3-night-<time>, after the run's label; an
    opponent checkpoint by its run folder, and a learning rate other than PPO's
    default after the shape."""
    label = config.against
    against = Path(label).parent.name if isCheckpoint(label) else label
    name = f"{config.side.value}-vs-{against}-{network.label}-{episode}"
    if config.runLabel:
        name = f"{config.runLabel}-{name}"
    if config.fixedSeed is not None:
        name += f"-fixed{config.fixedSeed}"
    if config.init:
        name += "-init"
    if config.ppo.learningRate != PPOConfig().learningRate:
        name += f"-lr{config.ppo.learningRate:g}"
    return f"{name}-{datetime.now():%Y%m%d-%H%M%S}"


def startCheckpoint(config: TrainConfig) -> Checkpoint | None:
    """The checkpoint to start from (init), checked to be the learner's side."""
    if not config.init:
        return None
    checkpoint = Checkpoint.load(checkpointPath(config.init))
    if checkpoint.side != config.side.value:
        raise ValueError(f"{config.init} is a {checkpoint.side} checkpoint; this run trains {config.side.value}")
    return checkpoint


def run(request: TrainRequest) -> TrainResult:
    """Train `config.side` against the config's frozen training opponents,
    evaluated against its eval opponents; returns the run's checkpoints and
    rates. Every env, worker and writer it opens is closed when it ends, also
    on an error."""
    started = time.time()
    config = request.config
    episode = _checkedEpisode(request.game, config)
    init = startCheckpoint(config)
    network = init.network if init is not None else config.network or NetworkSpec()
    envs = RunEnvs.of(request.game, config, episode)
    torch.manual_seed(config.seed)
    bar = _passBar(envs.evaluation, request, episode)
    with ExitStack() as resources:
        learner = Learner.build(resources, envs, request, network, init)
        runId = runName(config, network, episode)
        outputs = RunOutputs.open(resources, request, network, runId)
        outputs.recordBaseline(bar)
        labels = [opponent.label for opponent in config.evaluated]
        evaluation = EvaluationTracker(learner.testEnvs, outputs.writer, config.side, bar, labels)
        bestRate = learner.algorithm.run_training(_trainerParams(learner, evaluation, outputs, bar)).best_score
        log.info(
            f"{'PASS' if bar.passed(bestRate) else 'FAIL'}: best {config.metric} rate {bestRate:.1%}, "
            f"pass at {bar.passAt:.1%} (random {bar.baseline:.1%})"
        )
        outputs.save(LAST, learner, evaluation)
        log.info(f"saved {outputs.folder / BEST} and {LAST}")
    return TrainResult(
        runId,
        outputs.folder / BEST,
        outputs.folder / LAST,
        bestRate,
        bar.baseline,
        bar.passAt,
        evaluation.lastRate,
        tuple(evaluation.curve),
        time.time() - started,
    )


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
    """What the run is judged by: a random learner's rate against the same eval
    opponents, and the pass mark (the config's, or that plus its target)."""
    config, side = request.config, request.config.side
    baseline = randomRate(makeEnv, side, config.metric, config.evalEpisodes)
    passAt = config.passAt if config.passAt is not None else baseline + config.target
    log.info(
        f"a random {side.value} has a {config.metric} rate of {baseline:.1%} against "
        f"{', '.join(opponent.label for opponent in config.evaluated)} "
        f"({episode}); pass at {passAt:.1%}"
    )
    return PassBar(config.metric, baseline, passAt)


def _trainerParams(
    learner: Learner, evaluation: EvaluationTracker, outputs: RunOutputs, bar: PassBar
) -> OnPolicyTrainerParams:
    """Tianshou's training loop for the run, as its config says."""
    config = outputs.request.config
    return OnPolicyTrainerParams(
        training_collector=learner.collector,
        test_collector=learner.testCollector,
        test_step_num_episodes=config.evalEpisodes,
        test_fn=evaluation.beforeTest,
        compute_score_fn=evaluation.evaluate,
        save_best_fn=lambda _: outputs.save(BEST, learner, evaluation),
        stop_fn=None if config.fullBudget else bar.passed,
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
    )


if __name__ == "__main__":
    main()
