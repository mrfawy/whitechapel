"""The warm-up's plans, by side (doc/rl-review.md R6.6).

reinforcement: curricula of training runs, easy first, each stage starting from
the last one's network. imitation: a new network copies the side's sensible bot.
"""

from rl.episode import Episode
from rl.side import Side
from training.curriculum.stage import Stage
from training.imitation.imitation_stage import ImitationStage

JACK = [
    # one fixed setup replayed: heading home pays (the distance shaping)
    Stage("fixed-night", "random", Episode.night, passAt=0.80, budget=100_000, fixedSeed=3),
    # any setup, night 1: heading home from anywhere
    Stage("nights-random", "random", Episode.night, passAt=0.60, budget=200_000),
    # night 1 against police who hunt him with the belief
    Stage("nights-heuristic", "heuristic", Episode.night, passAt=0.50, budget=300_000),
    # all four nights against random police: keeping it up
    Stage("games-random", "random", Episode.game, passAt=0.50, budget=300_000),
    # all four nights against the heuristic police (evasive, the best bot, wins ~17%)
    Stage("games-heuristic", "heuristic", Episode.game, passAt=0.20, budget=400_000),
]

POLICE = [
    # one fixed setup, a Jack who heads straight home: getting close to him pays
    # (the distance shaping), then cutting him off (random police: 10%, heuristic: 25%)
    Stage("fixed-night", "shortest_path", Episode.night, passAt=0.60, budget=100_000, fixedSeed=3),
    # any setup, night 1 (a single night is hard for the police: heuristic 25%, random 12%)
    Stage("nights-shortest", "shortest_path", Episode.night, passAt=0.25, budget=200_000),
    # all four nights: the hideout narrows night after night (heuristic 95%, random 25%)
    Stage("games-shortest", "shortest_path", Episode.game, passAt=0.70, budget=300_000),
    # all four nights against the evasive Jack (heuristic 88%, random 38%)
    Stage("games-evasive", "evasive", Episode.game, passAt=0.70, budget=400_000),
]

STAGES = {Side.jack: JACK, Side.police: POLICE}

IMITATION: dict[Side, list[Stage | ImitationStage]] = {
    # the evasive Jack, against police who hunt with the belief and police who don't
    Side.jack: [ImitationStage("imitate-evasive", "evasive", ("heuristic", "random"), decisions=40_000)],
    # the heuristic police, against a Jack who evades, one who heads straight home and one who wanders
    Side.police: [
        ImitationStage(
            "imitate-heuristic", "heuristic", ("evasive", "shortest_path", "wander"), decisions=60_000, keep=0.25
        )
    ],
}

PLANS: dict[str, dict[Side, list[Stage | ImitationStage]]] = {
    "reinforcement": {side: list(stages) for side, stages in STAGES.items()},
    "imitation": IMITATION,
}
