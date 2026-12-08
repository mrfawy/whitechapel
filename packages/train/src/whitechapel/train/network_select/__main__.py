"""Run a network selection (train/network_select/): `make network-select` runs
the one packages/train/config/network_select.toml describes, `make network-select ARGS=--report`
prints its report. It resumes where it stopped.

Each side's candidates are every combination of the values its tables list
([jack.actor] and [jack.critic] in Whitechapel: the side's value, then the
network). A single value is the same for every candidate, and a critic key left
out takes each candidate's actor value:

    [police.actor]
    layers = [2, 3]
    hidden = [64, 128]
    head-width = 64

    [police.critic]
    hidden = 32        # every candidate's critic 32 wide, its other keys the actor's

    make network-select                  # packages/train/config/network_select.toml
    make network-select ARGS=--report

(the config file names the game: game = "whitechapel")
"""

import argparse

from whitechapel.agents.networks import NetworkKind, NetworkSpec
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.game import Game
from whitechapel.train import paths
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.network_arguments import FIELDS, ROLES
from whitechapel.train.network_select.candidate_grid import candidateGrid
from whitechapel.train.network_select.network_select import NetworkSelect
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    args = parseArgs(game, argv)
    try:
        selection = NetworkSelect(configOf(game, args), game)
        if args.report:
            print(selection.writeReport())
            return
        with logToFile(paths.NETWORK_SELECTIONS / args.name / "network_select.log"):
            selection.run()
    except ValueError as e:
        raise SystemExit(str(e)) from e


def parseArgs(game: Game, argv: list[str] | None = None) -> argparse.Namespace:
    d = NetworkSelectConfig
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument("--name", required=True, help="its folder: training/network_selections/<name>/")
    p.add_argument(
        "--imports", nargs="*", default=[], help="earlier networks: a side's is its candidates' teacher (else its bot)"
    )
    p.add_argument("--seed", type=int, default=d.seed, help="the master seed, which every other seed comes from")
    p.add_argument("--games", type=int, default=d.games, help="games per pairing of the payoff matrix")
    p.add_argument("--budget", type=int, default=d.budget, help="decisions every candidate trains each round")
    p.add_argument("--epsilon", type=float, default=d.epsilon, help="share of an opponent mix spread evenly")
    p.add_argument("--finalists", type=int, default=d.finalists, help="the fewest candidates a side drops to")
    p.add_argument("--drop-after", type=int, default=d.dropAfter, help="rounds in a row clearly behind before a drop")
    p.add_argument("--max-rounds", type=int, default=d.maxRounds, help="the most rounds after the warm-up")
    p.add_argument(
        "--stable-below", type=float, default=d.stableBelow, help="stop once the Nash mixes move less than this ..."
    )
    p.add_argument("--stable-rounds", type=int, default=d.stableRounds, help="... for this many rounds in a row")
    p.add_argument("--envs", type=int, default=d.envs, help="worker processes per training run")
    p.add_argument("--parallel", type=int, default=d.parallel, help="training runs at a time")
    p.add_argument("--learning-rate", type=float, default=d.learningRate, help="PPO's step size")
    for side in game.sides:
        for role in ROLES:
            whose = f"the {side.value} candidates' {role}s'"
            flag = f"--{side.value}-{role}-"
            actor = role == "actor"
            p.add_argument(
                flag + "net",
                nargs="+",
                choices=[kind.value for kind in NetworkKind],
                default=[NetworkSpec().kind.value] if actor else [None],
                help=f"{whose} kinds",
            )
            for name, text in (
                ("layers", "message-passing layers"),
                ("hidden", "widths"),
                ("head-width", "head widths"),
                ("head-layers", "head layers"),
            ):
                p.add_argument(
                    flag + name,
                    nargs="+",
                    type=int,
                    default=[None],
                    help=f"{whose} {text}" + ("" if actor else " (default: the actor's)"),
                )
    p.add_argument("--report", action="store_true", help="print the report so far, and run nothing")
    return parseWithConfig(p, argv)


def configOf(game: Game, args: argparse.Namespace) -> NetworkSelectConfig:
    candidates = tuple(
        candidate
        for side in game.sides
        for candidate in candidateGrid(
            side, *({field: getattr(args, f"{side.value}_{role}_{field}") for field in FIELDS} for role in ROLES)
        )
    )
    return NetworkSelectConfig(
        name=args.name,
        sides=game.sides,
        candidates=candidates,
        imports=tuple(args.imports),
        seed=args.seed,
        games=args.games,
        budget=args.budget,
        epsilon=args.epsilon,
        finalists=args.finalists,
        dropAfter=args.drop_after,
        maxRounds=args.max_rounds,
        stableBelow=args.stable_below,
        stableRounds=args.stable_rounds,
        envs=args.envs,
        parallel=args.parallel,
        learningRate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
