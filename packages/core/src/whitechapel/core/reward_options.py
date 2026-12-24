from dataclasses import dataclass

# the side key that names the side's reward shaper (its potential, by name), in a
# game whose sides are shaped by name (Whitechapel's, the toy's): a shaper
# selection sets it for each of its candidates (train/selection/shaper_selector.py)
SHAPER = "shaper"


@dataclass(frozen=True)
class RewardOptions:
    """A game's reward keys as a run config's options (`Game.rewardOptions`):
    `shared`, the keys of the whole game (a run config's top-level `[rewards]`
    table: Whitechapel's outcome and night-outcome), and `side`, the keys every
    side has its own value of, named without the side (a side's `[<side>.rewards]`
    table: Whitechapel's shaper and gamma). Each is a config class whose fields
    are options (core/option.py) defaulting to None, a key left out; the game
    maps the values given onto its reward settings (`Game.rewardsFor`), where
    the defaults live."""

    shared: type
    side: type
