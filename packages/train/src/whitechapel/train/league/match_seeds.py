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


POOL_SEEDS = 400_000_000  # where the generations' verdicts' seeds start
POOL_CELL_SEEDS = 10_000  # the seeds of one cell of a generation's verdict (an opponent, a seating)


def poolSeed(generation: int, opponentId: int, *, first: bool) -> int:
    """The first game's seed of a generation's verdict against a player of the
    fixed pool, from one seating: by generation, opponent and seating, not by
    pair, so every player the generation judges gets the same games there,
    apart from every other match's. A cell has POOL_CELL_SEEDS seeds, and an
    opponent's id stays below 50 (the pool joins first)."""
    return POOL_SEEDS + 1_000_000 * generation + 2 * POOL_CELL_SEEDS * opponentId + (0 if first else POOL_CELL_SEEDS)


def runSeed(responseId: int) -> int:
    """The first game's seed of a run's verdict: the same run always gets the same
    games, apart from the table's, the probes', the benchmarks' and the pool's."""
    return 3_000_000_000 + 1_000 * responseId
