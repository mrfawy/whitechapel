"""Train one side against a frozen opponent: the training run that the warm-up
and the league are made of (doc/rl-review.md R6.1). By hand:

    make train SIDE=jack OPPONENT=random EPISODE=night FIXED_SEED=3 PASS_AT=0.8   # a pipeline check
    make train SIDE=police OPPONENT=evasive EPISODE=game PASS_AT=0.7 INIT=<checkpoint>
    uv run --group train python -m training.train --help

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

Each run has a name, e.g. jack-vs-heuristic-gnn2-night-<time>, used for:
  training/logs/tb/<run>/        TensorBoard: Tianshou's train/test/update curves,
                                 eval/<metric>_rate and eval/random_<metric>_rate
  training/checkpoints/<run>/    best.pt (best evaluation rate), last.pt
The console gets one line per epoch. Watch a checkpoint play: make watch.
"""

import argparse
import functools
import random
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tianshou.algorithm import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import TensorboardLogger
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from rl import checkpoints
from rl.networks import NETS, build
from rl.policies import Policy, make, names
from rl.reward_config import RewardConfig
from rl.side import Side
from rl.single_agent import SingleAgentEnv
from training.train_result import TrainResult

CHECKPOINTS = Path(__file__).parent / "checkpoints"
TB_LOGS = Path(__file__).parent / "logs" / "tb"
METRICS = ("win", "arrest")


def envFactory(
    side: Side, opponent: Policy, single_night: bool, fixedSeed: int | None, rewards: RewardConfig, belief: bool
) -> Callable[[], SingleAgentEnv]:
    """A picklable env constructor (SubprocVectorEnv sends it to the workers)."""
    return functools.partial(
        SingleAgentEnv,
        side,
        opponent=opponent,
        fixedSeed=fixedSeed,
        single_night=single_night,
        rewards=rewards,
        police_belief=belief,
    )


def vectorEnv(makeEnv: Callable[[], SingleAgentEnv], n: int) -> SubprocVectorEnv:
    """`n` envs in worker processes, started with spawn, not fork: a forked worker
    that runs PyTorch (a network opponent) can deadlock on locks copied from the
    parent once the parent has used PyTorch itself."""
    return SubprocVectorEnv([makeEnv for _ in range(n)], context="spawn")


def rate(side: Side, metric: str, finished: int, jackWins: int, arrests: int) -> float:
    """The learner's win rate, or the arrest rate, from the envs' counters."""
    if not finished:
        return 0.0
    if metric == "arrest":
        return arrests / finished
    wins = jackWins if side == Side.jack else finished - jackWins
    return wins / finished


def randomRate(makeEnv, side: Side, metric: str, episodes: int, seed: int = 10_000) -> float:
    """The metric for a random learner against the same opponent: the baseline."""
    env = makeEnv()
    rng = random.Random(seed)
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, _, done, _, _ = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
    return rate(side, metric, env.finishedEpisodes, env.jackWins, env.arrests)


def runName(args, side: Side, opponent: Policy) -> str:
    against = Path(args.opponent).parent.name if args.opponent.endswith(".pt") else args.opponent
    net = args.net + (str(args.layers) if args.net in ("gnn", "gat") else "")
    name = f"{side.value}-vs-{against}-{net}-{args.episode}"
    if args.fixed_seed is not None:
        name += f"-fixed{args.fixed_seed}"
    if args.init:
        name += "-init"
    return f"{name}-{datetime.now():%Y%m%d-%H%M%S}"


def initFrom(args, side: Side) -> dict | None:
    """The checkpoint to start from (--init), checked to be this side's. Its
    network shape replaces --net/--hidden/--layers."""
    if not args.init:
        return None
    from rl.policies import checkpointPath

    ck = torch.load(checkpointPath(args.init), map_location="cpu")
    if Side(ck["side"]) != side:
        raise SystemExit(f"{args.init} is a {ck['side']} checkpoint; this run trains {side.value}")
    args.net, args.hidden, args.layers = ck.get("net", "mlp"), ck["hidden"], ck.get("layers", 0)
    return ck


def parseArgs(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--side", choices=[s.value for s in Side], default="jack", help="the learner")
    p.add_argument(
        "--opponent",
        default="random",
        help=f"the other side's policy: a name (jack: {', '.join(names(Side.jack))}; "
        f"police: {', '.join(names(Side.police))}) or a checkpoint .pt",
    )
    p.add_argument("--episode", choices=["night", "game"], default="night", help="one night or the whole game")
    p.add_argument("--metric", choices=METRICS, default="win", help="learner win rate, or arrest rate")
    p.add_argument("--target", type=float, default=0.20, help="required gain over a random learner")
    p.add_argument("--pass-at", type=float, default=None, help="absolute rate to reach instead of --target")
    p.add_argument(
        "--full-budget",
        action="store_true",
        help="train for the whole budget instead of stopping once the run passes (the league)",
    )
    p.add_argument("--decisions", type=int, default=300_000, help="budget in learner decisions")
    p.add_argument("--epoch", type=int, default=20_000, help="decisions between evaluations")
    p.add_argument("--envs", type=int, default=7)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fixed-seed", type=int, default=None, help="pipeline check: replay this one game every episode")
    p.add_argument(
        "--jack-distance",
        type=float,
        default=RewardConfig().jack_distance,
        help="weight of Jack's distance-to-hideout shaping (R5)",
    )
    p.add_argument(
        "--police-distance",
        type=float,
        default=RewardConfig().police_distance,
        help="weight of the police's nearest-officer-to-Jack shaping (R5)",
    )
    p.add_argument(
        "--net",
        choices=NETS,
        default="gnn",
        help="mlp (flat, B6), gnn (R3: neighbours averaged) or gat (R3: GATv2 attention)",
    )
    p.add_argument("--hidden", type=int, default=None, help="width (default: mlp 256, gnn 64)")
    p.add_argument("--layers", type=int, default=2, help="gnn message-passing layers (0: per-node head)")
    p.add_argument(
        "--init",
        default=None,
        help="start from this checkpoint (e.g. the previous warm-up stage's network); its network shape wins",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parseArgs(argv)
    try:
        opponent = make(Side(args.side).opponent, args.opponent)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    run(args, opponent)


def run(args, opponent: Policy, runPrefix: str | None = None) -> TrainResult:
    """Train `args.side` against the frozen `opponent` (any Policy, e.g. a mix)."""
    side = Side(args.side)
    init = initFrom(args, side)
    belief = side == Side.police or opponent.readsBelief
    rewards = RewardConfig(jack_distance=args.jack_distance, police_distance=args.police_distance)
    if not belief:  # no belief to shape police rewards with
        rewards = RewardConfig(
            jack_distance=args.jack_distance,
            police_distance=args.police_distance,
            police_location=0.0,
            police_hideout=0.0,
        )
    makeEnv = envFactory(side, opponent, args.episode == "night", args.fixed_seed, rewards, belief)

    torch.manual_seed(args.seed)
    baseline = randomRate(makeEnv, side, args.metric, args.eval_episodes)
    passAt = args.pass_at if args.pass_at is not None else baseline + args.target
    what = f"{args.metric} rate"
    print(
        f"a random {side.value} has a {what} of {baseline:.1%} against {opponent.name} "
        f"({args.episode}); pass at {passAt:.1%}",
        flush=True,
    )

    probe = makeEnv()
    hidden = args.hidden or (256 if args.net == "mlp" else 64)
    actor, critic = build(args.net, side, probe.observation_space, probe.action_space.n, hidden, args.layers)
    if init is not None:
        actor.load_state_dict(init["actor"])
        critic.load_state_dict(init["critic"])
        print(f"starting from {args.init} ({init.get('meta', {}).get('run', '?')})", flush=True)
    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=lambda logits: Categorical(logits=logits),
        action_space=probe.action_space,
        observation_space=probe.observation_space,
        action_scaling=False,
        action_bound_method=None,
    )
    algorithm = PPO(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=3e-4),
        gamma=rewards.gamma(side),
        gae_lambda=0.95,
        eps_clip=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
    )
    envs = vectorEnv(makeEnv, args.envs)
    envs.seed(args.seed)
    testEnvs = vectorEnv(makeEnv, args.envs)
    testEnvs.seed(args.seed + 10_000)
    collector = Collector(algorithm, envs, VectorReplayBuffer(4096, args.envs))
    testCollector = Collector(algorithm, testEnvs)

    runId = (runPrefix + "-" if runPrefix else "") + runName(args, side, opponent)
    runCheckpoints = CHECKPOINTS / runId
    writer = SummaryWriter(str(TB_LOGS / runId))
    writer.add_text("args", str(vars(args)))
    writer.add_scalar(f"eval/random_{args.metric}_rate", baseline, 0)
    logger = TensorboardLogger(writer, update_interval=1)  # counted in updates, not steps
    print(f"run {runId}: TensorBoard (make tensorboard) and {runCheckpoints}", flush=True)

    start, envStep, lastRate = time.time(), 0, 0.0

    def onTest(epoch, step):
        nonlocal envStep
        envStep = step or 0
        for counter in ("finishedEpisodes", "jackWins", "arrests"):
            testEnvs.set_env_attr(counter, 0)

    def evaluate(stats) -> float:
        # from the real outcomes the test envs counted, not from returns (shaping
        # can push a lost game's return above 0)
        nonlocal lastRate
        lastRate = rate(
            side, args.metric, *(sum(testEnvs.get_env_attr(c)) for c in ("finishedEpisodes", "jackWins", "arrests"))
        )
        writer.add_scalar(f"eval/{args.metric}_rate", lastRate, envStep)
        print(
            f"{envStep:>8} decisions  {time.time() - start:6.0f}s  {what} {lastRate:.1%} "
            f"(random {baseline:.1%}, pass at {passAt:.1%})",
            flush=True,
        )
        return lastRate

    def saveCheckpoint(fileName: str, value: float):
        meta = {
            "run": runId,
            "decisions": envStep,
            "win_rate" if args.metric == "win" else "arrest_rate": value,
            "metric": args.metric,
            "opponent": args.opponent,
            "init": args.init,
            "args": vars(args),
        }
        checkpoints.save(runCheckpoints / fileName, side, actor, critic, args.net, hidden, args.layers, meta)

    result = algorithm.run_training(
        OnPolicyTrainerParams(
            training_collector=collector,
            test_collector=testCollector,
            test_step_num_episodes=args.eval_episodes,
            test_fn=onTest,
            compute_score_fn=evaluate,
            save_best_fn=lambda _: saveCheckpoint("best.pt", lastRate),
            stop_fn=None if args.full_budget else (lambda r: r >= passAt),
            max_epochs=max(1, args.decisions // args.epoch),
            epoch_num_steps=args.epoch,
            collection_step_num_env_steps=2048,
            update_step_num_repetitions=4,
            batch_size=256,
            test_in_training=False,
            logger=logger,
            verbose=False,
            show_progress=False,
        )
    )
    best = result.best_score
    verdict = "PASS" if best >= passAt else "FAIL"
    print(f"{verdict}: best {what} {best:.1%}, pass at {passAt:.1%} (random {baseline:.1%})")
    saveCheckpoint("last.pt", lastRate)
    print(f"saved {runCheckpoints / 'best.pt'} and last.pt")
    envs.close()
    testEnvs.close()
    writer.close()
    return TrainResult(runId, runCheckpoints / "best.pt", runCheckpoints / "last.pt", best, baseline, passAt, lastRate)


if __name__ == "__main__":
    main()
