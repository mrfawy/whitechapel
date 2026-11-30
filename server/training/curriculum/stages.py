"""The curricula, by side: easy first, each stage starting from the last one's network."""

from rl.side import Side
from training.curriculum.stage import Stage

JACK = [
    # one fixed setup replayed: heading home pays (the distance shaping)
    Stage("fixed-night", "random", "night", passAt=0.80, budget=100_000, fixedSeed=3),
    # any setup, night 1: heading home from anywhere
    Stage("nights-random", "random", "night", passAt=0.60, budget=200_000),
    # night 1 against police who hunt him with the belief
    Stage("nights-heuristic", "heuristic", "night", passAt=0.50, budget=300_000),
    # all four nights against random police: keeping it up
    Stage("games-random", "random", "game", passAt=0.50, budget=300_000),
    # all four nights against the heuristic police (evasive, the best bot, wins ~17%)
    Stage("games-heuristic", "heuristic", "game", passAt=0.20, budget=400_000),
]

STAGES = {Side.jack: JACK}
