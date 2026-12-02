"""What each side copies in the warm-up (doc/rl-review.md R6.6)."""

from rl.side import Side
from training.imitation.imitation_stage import ImitationStage

WARM_UP: dict[Side, ImitationStage] = {
    # the evasive Jack, against police who hunt with the belief and police who don't
    Side.jack: ImitationStage("imitate-evasive", "evasive", ("heuristic", "random"), decisions=40_000),
    # the heuristic police, against a Jack who evades, one who heads straight home and one who wanders
    Side.police: ImitationStage(
        "imitate-heuristic", "heuristic", ("evasive", "shortest_path", "wander"), decisions=60_000, keep=0.25
    ),
}
