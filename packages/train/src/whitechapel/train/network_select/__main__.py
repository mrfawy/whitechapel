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

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train import paths
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.network_options import addNetworkOptions, networkOptions, rolePrefix
from whitechapel.train.network_select.candidate import Candidate
from whitechapel.train.network_select.candidate_grid import candidateGrid
from whitechapel.train.network_select.network_select import NetworkSelect
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.reward_tables import addRewardOptions, rewardsOf
from whitechapel.train.side_options import addSideOptions, sideOptionsOf
from whitechapel.train.side_roles import SideRoles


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
    """The selection's options: its settings, the game's rewards, and per side
    the game declares its pool, what its warm-up copies, its rewards and PPO
    settings and the grid of its candidates' shapes (every combination of the
    values listed)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument("--name", required=True, help="its folder: training/network_selections/<name>/")
    p.add_argument("--report", action="store_true", help="print the report so far, and run nothing")
    addOptions(p, NetworkSelectConfig)
    addRewardOptions(p, game)
    for side in game.sides:
        addOptions(p, SideRoles, prefix=side.value, side=side.value, opponent=side.opponent.value)
        addSideOptions(p, ImitateConfig, side)
        addSideOptions(p, PPOConfig, side)
        addNetworkOptions(p, f"the {side.value} candidates'", prefix=side.value, many=True)
    return parseWithConfig(p, argv)


def configOf(game: Game, args: argparse.Namespace) -> NetworkSelectConfig:
    """The selection the options describe."""
    candidates = tuple(candidate for side in game.sides for candidate in candidatesOf(args, side))
    roles = {side.value: SideRoles(**optionsOf(SideRoles, args, prefix=side.value)) for side in game.sides}
    return NetworkSelectConfig(
        name=args.name,
        sides=game.sides,
        candidates=candidates,
        roles=roles,
        imitate={side.value: sideOptionsOf(ImitateConfig, args, side) for side in game.sides},
        rewards={side.value: rewardsOf(game, args, side) for side in game.sides},
        ppo={side.value: sideOptionsOf(PPOConfig, args, side) for side in game.sides},
        **optionsOf(NetworkSelectConfig, args),
    )


def candidatesOf(args: argparse.Namespace, side: Side) -> tuple[Candidate, ...]:
    """The side's candidates: every combination of its actor's and critic's listed shape values."""
    actor, critic = (
        optionsOf(networkOptions(), args, prefix=rolePrefix(side.value, role), many=True)
        for role in ("actor", "critic")
    )
    return candidateGrid(side, actor, critic)


if __name__ == "__main__":
    main()
