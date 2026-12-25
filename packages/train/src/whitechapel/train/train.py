"""One training run: one side's network changed by an objective, evaluated
against frozen opponents, and saved. The run every selector is made of
(doc/selectors.md): the league's runs (doc/rl-review.md R6.1) and its warm-up,
a selection's trials and warm-ups all hand the trainer the same
run definition (TrainConfig), filled with different values. By
hand: `make train` runs the one packages/train/config/train.toml describes (its
log: training/logs/train.log), `make train ARGS="--side police"` changes a flag
for one run, and `make train ARGS="--config <file>"` runs another file's.

A run config has two layers. The top says what the run is: the `--game`, the
`--side` trained, the `--objective`, its `--training-opponents` (one drawn per
game by weight: each spec[:weight], the game's bots by name or a checkpoint;
`--opponent X` is short for one) and `--eval-opponents` (the training opponents
when none are given), the games an evaluation plays (`--eval-games`), the
episode, the metric, the workers (`--envs`, and `--eval-workers` for the
evaluations), the seed (left out: a fresh one), and the whole game's rewards
(`[rewards]`, --rewards-...). Then a table per side, its
keys without the side's name: `[<side>] start` (the checkpoint it starts from;
left out, a new network of its `[<side>.actor]` and `[<side>.critic]` shape),
`[<side>.rewards]` (the side's own: Whitechapel's shaper and gamma),
`[<side>.ppo]` (PPO's settings, the budget, eval-every and patience),
`[<side>.imitate]` (teacher, max-rounds) and `[<side>.auxiliary]` (the
auxiliary step, for an actor with auxiliary heads; doc/auxiliary-heads.md). The
run uses the table of its side; the other side's is read and checked, unused.

Whatever the objective, an evaluation plays the run's evaluation games as
matches (train/run_evaluator.py): each eval opponent its exact share of
`--eval-games` by weight, on seeds drawn from the run's seed, each game the
run's episode, the side's random bot once on the same games as the baseline.

The objectives (train/objective.py):
  ppo       masked PPO against the training opponents, evaluated every
            eval-every decisions of its budget, until the budget is spent or
            `patience` evaluations in a row gain nothing beyond noise over the
            last gain (train/ppo_run.py)
  imitate   the side's network copies its teacher from the teacher's games
            against the training opponents, then in DAgger's rounds on its own
            games, evaluated after each round (train/imitation/imitate.py)

Each run has a name, e.g. jack-vs-heuristic-gnn3-night-<time> (after
`--run-label` and a dash, when it has one), used for:
  training/logs/tb/<run>/        TensorBoard: Tianshou's training/update/info curves,
                                 eval/<metric>_rate (every eval opponent's games),
                                 eval/<opponent>/<metric>_rate (each one's) and
                                 eval/random_<metric>_rate, the run's config (PPO's
                                 settings too) and why it stopped, as text
  training/checkpoints/<run>/    best.pt (best evaluation rate), last.pt, and for a
                                 PPO run evaluations/<decisions>.pt (each evaluation's
                                 network) and, with --telemetry (on unless
                                 --no-telemetry), traces/eval-<decisions>.games.parquet
                                 and .decisions.parquet (its games: doc/telemetry.md)
The console gets one line per evaluation. Watch a checkpoint play: jack (or police) in packages/ui/config/play.toml.
"""

import argparse
import logging
from collections.abc import Callable

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.policy_registry import POLICIES
from whitechapel.train import paths, ppo_run
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.imitation import imitate
from whitechapel.train.objective import Objective
from whitechapel.train.reward_tables import addRewardOptions
from whitechapel.train.run_side_options import addRunSideOptions, runSideOf
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult
from whitechapel.train.weighted_opponent import WeightedOpponent

log = logging.getLogger(__name__)

# what each objective does with a run
OBJECTIVES: dict[Objective, Callable[[TrainRequest], TrainResult]] = {
    Objective.ppo: ppo_run.run,
    Objective.imitate: imitate.run,
}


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


def run(request: TrainRequest) -> TrainResult:
    """The run its config describes, by its objective."""
    log.info(f"{request.config.objective.value} run of {request.config.side.value}, seed {request.config.seed}")
    return OBJECTIVES[request.config.objective](request)


def parseArgs(game: Game, argv: list[str] | None = None) -> argparse.Namespace:
    """The training command's options: a run config's (addRunOptions)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addRunOptions(parser, game)
    return parseWithConfig(parser, argv)


def addRunOptions(parser: argparse.ArgumentParser, game: Game) -> None:
    """A run config's options: what the run is (the game, its choices of side,
    opponents, episode and metric, then TrainConfig's options and the whole
    game's rewards), and each side's table. A command that runs the trainer by
    a run config (a selection) adds them as they are, and reads them
    back with configOf."""
    addGameOption(parser)
    sides = [s.value for s in game.sides]
    parser.add_argument("--side", choices=sides, default=sides[0], help="the side trained: its table is the run's")
    bots = "; ".join(f"{side.value}: {', '.join(POLICIES.names(side))}" for side in game.sides)
    parser.add_argument(
        "--training-opponents",
        nargs="*",
        default=None,
        metavar="SPEC[:WEIGHT]",
        help=f"the other side's policies it trains against, one drawn per game by weight (even when left out): "
        f"each a name ({bots}) or a checkpoint .pt; random by default",
    )
    parser.add_argument("--opponent", default=None, help="short for one training opponent")
    parser.add_argument(
        "--eval-opponents",
        nargs="*",
        default=[],
        metavar="SPEC[:WEIGHT]",
        help="the policies its evaluations play, as the training opponents (none: the training opponents)",
    )
    parser.add_argument(
        "--episode",
        choices=game.episodes,
        default=None,
        help="what an episode is, shortest first (left out: a PPO run's the shortest, an imitation's the whole game)",
    )
    parser.add_argument("--metric", choices=game.metrics, default=WIN, help="the rate the learner is measured by")
    addOptions(parser, TrainConfig)
    addRewardOptions(parser, game)
    for side in game.sides:
        addRunSideOptions(parser, side)


def configOf(game: Game, args: argparse.Namespace) -> TrainConfig:
    """The TrainConfig the command line asks for: its top, and its side's table
    (every side's is read, so a mistake in the unused one shows too)."""
    tables = {side: runSideOf(game, args, side) for side in game.sides}
    table = tables[game.side(args.side)]
    return TrainConfig(
        side=game.side(args.side),
        trainingOpponents=trainingOpponentsOf(args),
        evalOpponents=tuple(WeightedOpponent.parse(text) for text in args.eval_opponents),
        episode=args.episode,
        metric=args.metric,
        rewards=table.rewards,
        network=table.network,
        start=table.start,
        ppo=table.ppo,
        schedule=table.schedule,
        imitate=table.imitate,
        auxiliary=table.auxiliary,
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


if __name__ == "__main__":
    main()
