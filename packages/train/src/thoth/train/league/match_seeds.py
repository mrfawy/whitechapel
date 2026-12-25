"""The seeds of a league's matches: the same pairing always gets the same games."""


def matchSeed(firstId: int, secondId: int) -> int:
    """The first game's seed of a match between two league players: the same
    pairing always gets the same games. Note: pairs collide once a second-side
    id passes 1000 (~250 generations); changing the formula would change which
    games new pairs play, so it stays."""
    return 100_000 + 1_000 * firstId + secondId


def probeSeed(generation: int, opponentId: int) -> int:
    """The first game's seed of a main exploiter's probe or check against a
    league player: the same generation and opponent get the same games, apart
    from the table's matches."""
    return 50_000_000 + 10_000 * generation + opponentId


def benchmarkSeed(opponentId: int) -> int:
    """The first game's seed of a benchmark's match against a league player: the
    same opponent always gets the same games, apart from the table's and the probes'."""
    return 200_000_000 + opponentId
