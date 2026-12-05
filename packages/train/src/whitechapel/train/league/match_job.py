from dataclasses import dataclass


@dataclass(frozen=True)
class MatchJob:
    """An evaluation match to play: a player of the game's first side and one of
    its second, by spec (a bot name or a checkpoint path), `games` whole games
    from seed `seed` on."""

    firstSpec: str
    secondSpec: str
    games: int
    seed: int
