from dataclasses import dataclass


@dataclass(frozen=True)
class MatchJob:
    """An evaluation match to play: a Jack and a police player by spec (a bot
    name or a checkpoint path), `games` whole games from seed `seed` on."""

    jackSpec: str
    policeSpec: str
    games: int
    seed: int
