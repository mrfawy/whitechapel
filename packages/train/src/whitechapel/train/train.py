"""Train one side against a frozen opponent: the training run that the warm-up
and the league are made of (doc/rl-review.md R6.1). By hand: `make train`
runs the one packages/train/config/train.toml describes (its log: training/logs/train.log), and
`make train ARGS="--side police"` changes a flag for one run.

The learner (masked PPO, GNN by default) plays `--side` of `--game`; the
opponent is any policy (the game's bots by name, or a checkpoint) and stays
frozen. Several opponents make a pool: each episode draws one, by `--weights`
(equal shares without them). The game's env runs what the learner's observation and the opponent
read, and no more (Whitechapel's police belief: ~12x slower).

Pass check, on `--metric` (the learner's win rate, or one of the game's own rates):
  default     beat a random learner of the same side, against the same
              opponent, by `--target` points
  --pass-at   reach an absolute rate instead (e.g. a scripted bot's rate)

`--init <checkpoint>` starts from a saved network's actor and critic (and takes
the network shape from it), as each warm-up stage starts from the previous one.

At the end, the network the run started from and the one it ended with play the
same `--eval-episodes` whole games against each training opponent and each
`--fixed-pool` opponent, and the run's summary.txt says against which the end
network is better or worse beyond noise (train/end_check.py).

Each run has a name, e.g. jack-vs-heuristic-gnn3-night-<time>, used for:
  training/logs/tb/<run>/        TensorBoard: Tianshou's train/test/update curves,
                                 eval/<metric>_rate and eval/random_<metric>_rate,
                                 the run's config (PPO's settings too) as text
  training/checkpoints/<run>/    start.pt (before any training), best.pt (best
                                 evaluation rate), last.pt, summary.txt
The console gets one line per epoch. Watch a checkpoint play: jack (or police) in packages/ui/config/play.toml.
"""

import argparse
import functools
import logging
import time
from contextlib import ExitStack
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
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN, rateKey
from whitechapel.train import paths
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.device import trainingDevice
from whitechapel.train.end_check import endCheck
from whitechapel.train.envs import envFactory, randomRate, vectorEnv
from whitechapel.train.evaluation_tracker import EvaluationTracker
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.network_arguments import addNetworkArguments, networkSpecOf
from whitechapel.train.opponent_pool import OpponentPool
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
        pool = OpponentPool.of(args.opponent, args.weights)
        opponent = pool.policy(functools.partial(makePolicy, game), config.side.opponent)
        with logToFile(paths.LOGS / "train.log"):
            log.info(f"{config.side.value} trains against {pool.describe()}")
            result = run(TrainRequest(game=game, config=config, opponent=opponent))
            summary = endCheck(game, config, pool, args.fixed_pool, result)
            (result.last.parent / "summary.txt").write_text(summary + "\n")
            log.info(summary)
    except ValueError as e:
        raise SystemExit(str(e)) from e


def parseArgs(game: Game, argv: list[str] | None = None) -> argparse.Namespace:
    defaults, steps = TrainConfig, PPOConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    sides = [s.value for s in game.sides]
    p.add_argument("--side", choices=sides, default=sides[0], help="the learner")
    bots = "; ".join(f"{side.value}: {', '.join(game.bots(side))}" for side in game.sides)
    p.add_argument(
        "--opponent",
        nargs="+",
        default=[defaults.opponentLabel],
        help=f"the other side's policy: a name ({bots}) or a checkpoint .pt; several make a pool",
    )
    p.add_argument(
        "--weights",
        type=float,
        nargs="*",
        default=[],
        help="each opponent's share of the episodes, in --opponent's order (equal shares without them)",
    )
    p.add_argument(
        "--fixed-pool",
        nargs="*",
        default=[],
        help="opponents the end check also plays (names or .pt), to see whether the run forgot how to beat them",
    )
    p.add_argument(
        "--episode", choices=game.episodes, default=game.episodes[0], help="what an episode is, shortest first"
    )
    p.add_argument("--metric", choices=game.metrics, default=WIN, help="the rate the learner is measured by")
    p.add_argument("--target", type=float, default=defaults.target, help="required gain over a random learner")
    p.add_argument("--pass-at", type=float, default=defaults.passAt, help="absolute rate to reach instead of --target")
    p.add_argument(
        "--full-budget",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="train for the whole budget instead of stopping once the run passes (the league)",
    )
    p.add_argument("--decisions", type=int, default=defaults.decisions, help="budget in learner decisions")
    p.add_argument("--epoch", type=int, default=defaults.epoch, help="decisions between evaluations")
    p.add_argument("--envs", type=int, default=defaults.envs, help="worker processes")
    p.add_argument(
        "--eval-episodes", type=int, default=defaults.evalEpisodes, help="games per evaluation and per end-check match"
    )
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--fixed-seed", type=int, default=None, help="pipeline check: replay this one game every episode")
    game.addRewardArguments(p)
    p.add_argument(
        "--learning-rate",
        type=float,
        default=steps.learningRate,
        help="PPO's step size (Adam): how far each update moves the network",
    )
    addNetworkArguments(p, "the new player's")
    p.add_argument(
        "--init",
        default=None,
        help="start from this checkpoint (e.g. the previous warm-up stage's network); its network shape wins",
    )
    return parseWithConfig(p, argv)


def configOf(game: Game, args: argparse.Namespace) -> TrainConfig:
    """The TrainConfig the command line asks for."""
    return TrainConfig(
        side=game.side(args.side),
        opponentLabel=OpponentPool.of(args.opponent, args.weights).label,
        episode=args.episode,
        metric=args.metric,
        target=args.target,
        passAt=args.pass_at,
        fullBudget=args.full_budget,
        decisions=args.decisions,
        epoch=args.epoch,
        envs=args.envs,
        evalEpisodes=args.eval_episodes,
        seed=args.seed,
        fixedSeed=args.fixed_seed,
        rewards=game.rewardsFrom(args),
        network=None if args.init else networkSpecOf(args),  # a checkpoint brings its own network
        init=args.init,
        ppo=PPOConfig(learningRate=args.learning_rate),
    )


def runName(config: TrainConfig, network: NetworkSpec, episode: str) -> str:
    """e.g. jack-vs-heuristic-gnn3-night-<time>; an opponent checkpoint by its run
    folder, and a learning rate other than PPO's default after the shape."""
    label = config.opponentLabel
    against = Path(label).parent.name if label.endswith(".pt") else label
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

        def save(fileName: str, evaluated: bool = True) -> None:
            """The network as it is now; saved before any evaluation, it has no rate."""
            meta = {
                "run": runId,
                "decisions": evaluation.decisions,
                "metric": config.metric,
                "opponent": config.opponentLabel,
                "init": config.init,
                "config": config.record(),
            }
            if evaluated:
                meta[rateKey(config.metric)] = evaluation.lastRate
            Checkpoint.of(side, network, actor, critic, meta).save(folder / fileName)

        save("start.pt", evaluated=False)  # the end check plays it
        result = algorithm.run_training(
            OnPolicyTrainerParams(
                training_collector=collector,
                test_collector=testCollector,
                test_step_num_episodes=config.evalEpisodes,
                test_fn=evaluation.beforeTest,
                compute_score_fn=evaluation.evaluate,
                save_best_fn=lambda _: save("best.pt"),
                stop_fn=None if config.fullBudget else (lambda rate: rate >= passAt),
                max_epochs=max(1, config.decisions // config.epoch),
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
    return TrainResult(
        runId, *checkpoints, best, baseline, passAt, evaluation.lastRate, curve, seconds, start=folder / "start.pt"
    )


if __name__ == "__main__":
    main()
