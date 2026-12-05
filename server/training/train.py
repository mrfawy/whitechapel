"""Train one side against a frozen opponent: the training run that the warm-up
and the league are made of (doc/rl-review.md R6.1). By hand: `make train`
runs the one config/train.toml describes (its log: training/logs/train.log), and
`make train ARGS="--side police"` changes a flag for one run.

The learner (masked PPO, GNN by default) plays `--side`; the opponent is any
policy (rl/policies: a name or a checkpoint) and stays frozen. Belief tracking is
on when the police learn or the opponent reads it, and off otherwise (~12x
faster).

Pass check, on `--metric` (the learner's win rate, or the arrest rate):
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
The console gets one line per epoch. Watch a checkpoint play: jack (or police) in config/play.toml.
"""

import argparse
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

from agents import makePolicy
from agents.checkpoint import Checkpoint
from agents.metric import Metric
from agents.networks import NetworkSpec
from agents.paths import checkpointPath
from cli.config_arguments import parseWithConfig
from rl.episode import Episode
from rl.policies import names
from rl.reward_config import RewardConfig
from rl.side import Side
from training import paths
from training.console import logToConsole, logToFile
from training.device import trainingDevice
from training.envs import envFactory, randomRate, vectorEnv
from training.evaluation_tracker import EvaluationTracker
from training.network_arguments import addNetworkArguments, networkSpecOf
from training.ppo import ppo
from training.ppo_config import PPOConfig
from training.train_config import TrainConfig
from training.train_request import TrainRequest
from training.train_result import TrainResult

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    args = parseArgs(argv)
    try:
        config = configOf(args)
        with logToFile(paths.LOGS / "train.log"):
            run(TrainRequest(config=config, opponent=makePolicy(config.side.opponent, args.opponent)))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    defaults, rewards, steps = TrainConfig(), RewardConfig(), PPOConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--side", choices=[s.value for s in Side], default=defaults.side.value, help="the learner")
    p.add_argument(
        "--opponent",
        default=defaults.opponentLabel,
        help=f"the other side's policy: a name (jack: {', '.join(names(Side.jack))}; "
        f"police: {', '.join(names(Side.police))}) or a checkpoint .pt",
    )
    p.add_argument(
        "--episode",
        choices=[e.value for e in Episode],
        default=defaults.episode.value,
        help="one night or the whole game",
    )
    p.add_argument(
        "--metric", choices=[m.value for m in Metric], default=defaults.metric.value, help="win rate or arrest rate"
    )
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
    p.add_argument("--eval-episodes", type=int, default=defaults.evalEpisodes, help="games per evaluation")
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--fixed-seed", type=int, default=None, help="pipeline check: replay this one game every episode")
    p.add_argument(
        "--jack-distance",
        type=float,
        default=rewards.jackDistance,
        help="weight of Jack's distance-to-hideout shaping (R5)",
    )
    p.add_argument(
        "--police-distance",
        type=float,
        default=rewards.policeDistance,
        help="weight of the police's nearest-officer-to-Jack shaping (R5)",
    )
    p.add_argument(
        "--learning-rate",
        type=float,
        default=steps.learningRate,
        help="PPO's step size (Adam): how far each update moves the network",
    )
    addNetworkArguments(p, "the new network's")
    p.add_argument(
        "--init",
        default=None,
        help="start from this checkpoint (e.g. the previous warm-up stage's network); its network shape wins",
    )
    return parseWithConfig(p, argv)


def configOf(args: argparse.Namespace) -> TrainConfig:
    """The TrainConfig the command line asks for."""
    return TrainConfig(
        side=Side(args.side),
        opponentLabel=args.opponent,
        episode=Episode(args.episode),
        metric=Metric(args.metric),
        target=args.target,
        passAt=args.pass_at,
        fullBudget=args.full_budget,
        decisions=args.decisions,
        epoch=args.epoch,
        envs=args.envs,
        evalEpisodes=args.eval_episodes,
        seed=args.seed,
        fixedSeed=args.fixed_seed,
        rewards=RewardConfig(jackDistance=args.jack_distance, policeDistance=args.police_distance),
        network=None if args.init else networkSpecOf(args),  # a checkpoint brings its own network
        init=args.init,
        ppo=PPOConfig(learningRate=args.learning_rate),
    )


def runName(config: TrainConfig, network: NetworkSpec) -> str:
    """e.g. jack-vs-heuristic-gnn3-night-<time>; an opponent checkpoint by its run
    folder, and a learning rate other than PPO's default after the shape."""
    label = config.opponentLabel
    against = Path(label).parent.name if label.endswith(".pt") else label
    name = f"{config.side.value}-vs-{against}-{network.label}-{config.episode.value}"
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
    if checkpoint.side != config.side:
        raise ValueError(f"{config.init} is a {checkpoint.side.value} checkpoint; this run trains {config.side.value}")
    return checkpoint


def run(request: TrainRequest) -> TrainResult:
    """Train `config.side` against the request's frozen opponent; returns the
    run's checkpoints and rates. Every env, worker and writer it opens is
    closed when it ends, also on an error."""
    started = time.time()
    config, opponent, side = request.config, request.opponent, request.config.side
    init = startCheckpoint(config)
    network = init.network if init is not None else config.network or NetworkSpec()
    belief = side == Side.police or opponent.readsBelief
    rewards = config.rewards if belief else config.rewards.withoutBelief()  # no belief to shape with
    makeEnv = envFactory(side, opponent, config.episode, config.fixedSeed, rewards, belief)

    torch.manual_seed(config.seed)
    baseline = randomRate(makeEnv, side, config.metric, config.evalEpisodes)
    passAt = config.passAt if config.passAt is not None else baseline + config.target
    what = f"{config.metric.value} rate"
    log.info(
        f"a random {side.value} has a {what} of {baseline:.1%} against {opponent.name} "
        f"({config.episode.value}); pass at {passAt:.1%}"
    )

    with ExitStack() as resources:
        probe = makeEnv()
        resources.callback(probe.close)
        actor, critic = network.build(side, probe.observation_space, int(probe.action_space.n))
        if init is not None:
            actor.load_state_dict(init.actor)
            critic.load_state_dict(init.critic)
            log.info(f"starting from {config.init} ({init.meta.get('run', '?')})")
        device = trainingDevice()
        actor, critic = actor.to(device), critic.to(device)
        log.info(f"the learner trains on {device}")
        algorithm = ppo(actor, critic, probe.observation_space, probe.action_space, config.ppo, rewards.gamma(side))
        envs = vectorEnv(makeEnv, config.envs)
        resources.callback(envs.close)
        envs.seed(config.seed)
        testEnvs = vectorEnv(makeEnv, config.envs)
        resources.callback(testEnvs.close)
        testEnvs.seed(config.seed + 10_000)
        collector = Collector(algorithm, envs, VectorReplayBuffer(config.ppo.buffer, config.envs))
        testCollector = Collector(algorithm, testEnvs)

        runId = (request.runPrefix + "-" if request.runPrefix else "") + runName(config, network)
        folder = (request.checkpoints or paths.CHECKPOINTS) / runId
        writer = SummaryWriter(str(paths.TB_LOGS / runId))
        resources.callback(writer.close)
        writer.add_text("config", str(config.record()))
        writer.add_scalar(f"eval/random_{config.metric.rateKey}", baseline, 0)
        log.info(f"run {runId}: TensorBoard (make tensorboard) and {folder}")
        evaluation = EvaluationTracker(testEnvs, writer, side, config.metric, baseline, passAt)

        def save(fileName: str) -> None:
            meta = {
                "run": runId,
                "decisions": evaluation.decisions,
                config.metric.rateKey: evaluation.lastRate,
                "metric": config.metric.value,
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
    return TrainResult(runId, *checkpoints, best, baseline, passAt, evaluation.lastRate, curve, seconds)


if __name__ == "__main__":
    main()
