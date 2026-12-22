"""Run a network selection (train/network_select/): `make network-select` runs
the one packages/train/config/network_select.toml describes, `make network-select ARGS=--report`
prints its report. It resumes where it stopped.

Each population's candidates are every combination of the values its tables
list ([player.jack.actor] and [player.jack.critic] in Whitechapel: the
population's name, then the network; [player.actor] for a symmetric game's one
population). A single value is the same for every candidate, and a critic key
left out takes each candidate's actor value:

    [player.police.actor]
    layers = [2, 3]
    hidden = [64, 128]
    head-width = 64

    [player.police.critic]
    hidden = 32        # every candidate's critic 32 wide, its other keys the actor's

    make network-select                  # packages/train/config/network_select.toml
    make network-select ARGS=--report

(the config file names the game: game = "whitechapel")
"""

import argparse

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.train import paths
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.network_options import addNetworkOptions, networkOptions, rolePrefix
from whitechapel.train.network_select.candidate import Candidate
from whitechapel.train.network_select.candidate_grid import candidateGrid
from whitechapel.train.network_select.network_select import NetworkSelect
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.population_prefix import flagPrefix
from whitechapel.train.population_roles import PopulationRoles
from whitechapel.train.ppo_options import addPopulationPpoOptions, populationPpoOf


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
    """The selection's options: its settings, and per population of the game
    (--player-<seat>-..., or --player-... in a symmetric game) its roles, its PPO
    settings and the grid of its candidates' shapes (every combination of the
    values listed)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument("--name", required=True, help="its folder: training/network_selections/<name>/")
    p.add_argument("--report", action="store_true", help="print the report so far, and run nothing")
    addOptions(p, NetworkSelectConfig)
    for players in populationsOf(game):
        prefix, opponents = flagPrefix(players), players.opponents(game).name
        addOptions(p, PopulationRoles, prefix=prefix, population=players.name, opponent=opponents)
        addPopulationPpoOptions(p, players)
        addNetworkOptions(p, f"the {players.name} candidates'", prefix=prefix, many=True)
    return parseWithConfig(p, argv)


def configOf(game: Game, args: argparse.Namespace) -> NetworkSelectConfig:
    """The selection the options describe."""
    every = populationsOf(game)
    candidates = tuple(candidate for players in every for candidate in candidatesOf(args, players))
    roles = {
        players.name: PopulationRoles(**optionsOf(PopulationRoles, args, prefix=flagPrefix(players)))
        for players in every
    }
    return NetworkSelectConfig(
        name=args.name,
        populations=every,
        candidates=candidates,
        roles=roles,
        ppo={players.name: populationPpoOf(args, players) for players in every},
        **optionsOf(NetworkSelectConfig, args),
    )


def candidatesOf(args: argparse.Namespace, players: Population) -> tuple[Candidate, ...]:
    """The population's candidates: every combination of its actor's and critic's listed shape values."""
    actor, critic = (
        optionsOf(networkOptions(), args, prefix=rolePrefix(flagPrefix(players), role), many=True)
        for role in ("actor", "critic")
    )
    return candidateGrid(players, actor, critic)


if __name__ == "__main__":
    main()
