"""The seeds of a league's matches: the same pairing always gets the same games."""


def matchSeed(oneId: int, otherId: int) -> int:
    """The first game's seed of every match between two league players, whichever
    seat each takes: the same pairing always gets the same games, and a
    symmetric game's two seatings play the same setups. Pairs collide once an id
    passes 1000 (~250 generations)."""
    low, high = sorted((oneId, otherId))
    return 100_000 + 1_000 * low + high


def probeSeed(generation: int, opponentId: int) -> int:
    """The first game's seed of a main exploiter's probe or check against a
    league player: the same generation and opponent get the same games, apart
    from the table's matches."""
    return 50_000_000 + 10_000 * generation + opponentId


def benchmarkSeed(opponentId: int) -> int:
    """The first game's seed of a benchmark's match against a league player: the
    same opponent always gets the same games, apart from the table's and the probes'."""
    return 200_000_000 + opponentId
