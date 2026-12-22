from whitechapel.core.population import Population


def flagPrefix(population: Population) -> str:
    """The prefix of a population's options: its config table's name as flags
    spell it ([player.police] in a file is --player-police-... on the command
    line; config_arguments.py turns the one into the other)."""
    return population.name.replace(".", "-")
