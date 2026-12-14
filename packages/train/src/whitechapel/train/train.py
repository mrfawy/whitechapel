"""Train one side against a frozen opponent: the training run that the warm-up
and the league are made of (doc/rl-review.md R6.1). By hand: `make train`
runs the one packages/train/config/train.toml describes (its log: training/logs/train.log), and
`make train ARGS="--side police"` changes a flag for one run.

The learner (masked PPO, GNN by default) plays `--side` of `--game`; the
opponent is any policy (the game's bots by name, or a checkpoint) and stays
frozen. The game's env runs what the learner's observation and the opponent
read, and no more (Whitechapel's police belief: ~12x slower).

Pass check, on `--metric` (the learner's win rate, or one of the game's own rates):
  default     beat a random learner of the same side, against the same
              opponent, by `--target` points
  --pass-at   reach an absolute rate instead (e.g. a scripted bot's rate)

`--init <checkpoint>` starts from a saved network's actor and critic (and takes
the network shape from it), as each warm-up stage starts from the previous one.

Each run has a name, e.g. jack-vs-heuristic-gnn3-night-<time>, used for:
  training/logs/tb/<run>/        TensorBoard: Tianshou's train/test/update curves,
                                 eval/<metric>_rate and eval/random_<metric>_rate,
                                 the run's config (PPO's settings too) as text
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
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter

from whitechapel.agents import makePolicy
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.paths import checkpointPath
from whitechapel.agents.spec import isCheckpoint
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN, rateKey
from whitechapel.core.policy_registry import POLICIES
from whitechapel.train import paths
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.device import trainingDevice
from whitechapel.train.envs import envFactory, randomRate, vectorEnv
from whitechapel.train.evaluation_tracker import EvaluationTracker
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.network_options import addNetworkOptions, networkSpecOf
from whitechapel.train.ppo import ppo
from whitechapel.train.ppo_config import PPOConfig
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
        opponent = makePolicy(game, config.side.opponent, args.opponent)
        with logToFile(paths.LOGS / "train.log"):
            run(TrainRequest(game=game, config=config, opponent=opponent))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def parseArgs(game: Game, argv: list[str] | None = None) -> argparse.Namespace:
    """The training command's options: the game's choices (side, opponent,
    episode, metric), then the options of TrainConfig, PPO's settings, the
    game's rewards and the new network."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    sides = [s.value for s in game.sides]
    p.add_argument("--side", choices=sides, default=sides[0], help="the learner")
    bots = "; ".join(f"{side.value}: {', '.join(POLICIES.names(side))}" for side in game.sides)
    p.add_argument(
        "--opponent",
        default=TrainConfig.opponentLabel,
        help=f"the other side's policy: a name ({bots}) or a checkpoint .pt",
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
        side=game.side(args.side),
        opponentLabel=args.opponent,
        episode=args.episode,
        metric=args.metric,
        rewards=replace(rewards, **optionsOf(type(rewards), args)),
        network=None if args.init else networkSpecOf(args),  # a checkpoint brings its own network
        ppo=PPOConfig(**optionsOf(PPOConfig, args)),
        **optionsOf(TrainConfig, args),
    )


def runName(config: TrainConfig, network: NetworkSpec, episode: str) -> str:
    """e.g. jack-vs-heuristic-gnn3-night-<time>; an opponent checkpoint by its run
    folder, and a learning rate other than PPO's default after the shape."""
    label = config.opponentLabel
    against = Path(label).parent.name if isCheckpoint(label) else label
    name = f"{config.side.value}-vs-{against}-{network.label}-{episode}"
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
    """Train `config.side` against the request's frozen opponent; returns the
    run's checkpoints and rates. Every env, worker and writer it opens is
    closed when it ends, also on an error."""
    started = time.time()
    game, config, opponent, side = request.game, request.config, request.opponent, request.config.side
    episode = config.episode or game.episodes[0]
    if episode not in game.episodes or config.metric not in game.metrics:
        raise ValueError(
            f"{game.name} has the episodes {', '.join(game.episodes)} and the metrics {', '.join(game.metrics)}, "
            f"not {episode!r} and {config.metric!r}"
        )
    init = startCheckpoint(config)
    network = init.network if init is not None else config.network or NetworkSpec()
    makeEnv = envFactory(game, side, opponent, episode, config.fixedSeed, config.rewards)

    torch.manual_seed(config.seed)
    baseline = randomRate(makeEnv, side, config.metric, config.evalEpisodes)
    passAt = config.passAt if config.passAt is not None else baseline + config.target
    what = f"{config.metric} rate"
    log.info(
        f"a random {side.value} has a {what} of {baseline:.1%} against {opponent.name} "
        f"({episode}); pass at {passAt:.1%}"
    )

    with ExitStack() as resources:
        probe = makeEnv()
        resources.callback(probe.close)
        actor, critic = network.build(probe.observation_space, int(probe.action_space.n), game.graph(side))
        if init is not None:
            actor.load_state_dict(init.actor)
            critic.load_state_dict(init.critic)
            log.info(f"starting from {config.init} ({init.meta.get('run', '?')})")
        device = trainingDevice()
        actor, critic = actor.to(device), critic.to(device)
        log.info(f"the learner trains on {device}")
        gamma = (config.rewards or game.defaultRewards()).gamma(side)
        algorithm = ppo(actor, critic, probe.observation_space, probe.action_space, config.ppo, gamma)
        envs = vectorEnv(makeEnv, config.envs)
        resources.callback(envs.close)
        envs.seed(config.seed)
        testEnvs = vectorEnv(makeEnv, config.envs)
        resources.callback(testEnvs.close)
        testEnvs.seed(config.seed + 10_000)
        collector = Collector(algorithm, envs, VectorReplayBuffer(config.ppo.buffer, config.envs))
        testCollector = Collector(algorithm, testEnvs)

        runId = (request.runPrefix + "-" if request.runPrefix else "") + runName(config, network, episode)
        folder = (request.checkpoints or paths.CHECKPOINTS) / runId
        writer = SummaryWriter(str(paths.TB_LOGS / runId))
        resources.callback(writer.close)
        writer.add_text("config", str(config.record()))
        writer.add_scalar(f"eval/random_{rateKey(config.metric)}", baseline, 0)
        log.info(f"run {runId}: TensorBoard (make tensorboard) and {folder}")
        evaluation = EvaluationTracker(testEnvs, writer, side, config.metric, baseline, passAt)

        def save(fileName: str) -> None:
            meta = {
                "run": runId,
                "decisions": evaluation.decisions,
                rateKey(config.metric): evaluation.lastRate,
                "metric": config.metric,
                "opponent": config.opponentLabel,
                "init": config.init,
                "config": config.record(),
            }
            Checkpoint.of(side, network, actor, critic, meta).save(folder / fileName)

        result = algorithm.run_training(
            OnPolicyTrainerParams(
                training_collector=collector,
                test_collector=testCollector,
                test_step_num_episodes=config.evalEpisodes,
                test_fn=evaluation.beforeTest,
                compute_score_fn=evaluation.evaluate,
                save_best_fn=lambda _: save("best.pt"),
                stop_fn=None if config.fullBudget else (lambda rate: rate >= passAt),
                # a budget of 0 trains nothing: the run's first evaluation, of its start network, is its only one
                max_epochs=max(1, config.decisions // config.epoch) if config.decisions > 0 else 0,
                epoch_num_steps=config.epoch,
                collection_step_num_env_steps=config.ppo.collectSteps,
                update_step_num_repetitions=config.ppo.repetitions,
                batch_size=config.ppo.batchSize,
                test_in_training=False,
                logger=TensorboardLogger(writer, update_interval=1),  # counted in updates, not steps
                verbose=False,
                show_progress=False,
            )
        )
        best = result.best_score
        verdict = "PASS" if best >= passAt else "FAIL"
        log.info(f"{verdict}: best {what} {best:.1%}, pass at {passAt:.1%} (random {baseline:.1%})")
        save("last.pt")
        log.info(f"saved {folder / 'best.pt'} and last.pt")
    checkpoints, curve = (folder / "best.pt", folder / "last.pt"), tuple(evaluation.curve)
    seconds = time.time() - started
    return TrainResult(runId, *checkpoints, best, baseline, passAt, evaluation.lastRate, curve, seconds)


if __name__ == "__main__":
    main()
