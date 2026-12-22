"""The warm-up (doc/rl-review.md R6.6): per population, a new network copies its
teacher (a scripted policy, or an earlier league's best main) before the
league, from the teacher's games against its opponents' pool.

`make league` and `make warmup` make the warm-up packages/train/config/league.toml names; this
command makes one by hand:

    uv run --all-packages python -m whitechapel.train.curriculum --game whitechapel \\
        --name w2 --population player.police --actor-layers 3 --actor-hidden 64 \\
        --player-police-teacher training/leagues/fast1/deploy/player.police.pt \\
        --player-jack-pool evasive shortest_path wander training/leagues/fast1/deploy/player.jack.pt
"""

import argparse

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.population import population, populationsOf
from whitechapel.train.console import logToConsole
from whitechapel.train.curriculum.warm_up import warmUp
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.network_options import addNetworkOptions, networkSpecOf
from whitechapel.train.population_prefix import flagPrefix
from whitechapel.train.population_roles import PopulationRoles

EVERY = "all"  # every population, in order


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    every = populationsOf(game)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument("--name", required=True, help="its folder: training/curricula/<name>/")
    p.add_argument(
        "--population",
        choices=[players.name for players in every] + [EVERY],
        default=EVERY,
        help=f"whose network ({EVERY}: each in turn, {', '.join(players.name for players in every)})",
    )
    p.add_argument("--seed", type=int, default=0)
    addNetworkOptions(p, "the new player's")
    for players in every:
        opponents = players.opponents(game).name
        addOptions(p, PopulationRoles, prefix=flagPrefix(players), population=players.name, opponent=opponents)
    args = parseWithConfig(p, argv)
    chosen = list(every) if args.population == EVERY else [population(game, args.population)]
    roles = {
        players.name: PopulationRoles(**optionsOf(PopulationRoles, args, prefix=flagPrefix(players)))
        for players in every
    }
    warmUp(game, args.name, {players: networkSpecOf(args) for players in chosen}, roles, args.seed)


if __name__ == "__main__":
    main()
